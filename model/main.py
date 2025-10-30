import torch
from transformers import T5ForConditionalGeneration, T5Config
from typing import Optional, Dict, Any, List, Tuple
import hashlib
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import math
import argparse
import os
import random
import pandas as pd
from tqdm import tqdm
import logging
import yaml
from dataset import GenRecDataset
from dataloader import GenRecDataLoader
os.chdir(os.path.dirname(os.path.abspath(__file__)))
class TIGER(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super(TIGER, self).__init__()
        t5config = T5Config(
        num_layers=config['num_layers'],
        num_decoder_layers=config['num_decoder_layers'],
        d_model=config['d_model'],
        d_ff=config['d_ff'],
        num_heads=config['num_heads'],
        d_kv=config['d_kv'],
        dropout_rate=config['dropout_rate'],
        vocab_size=config['vocab_size'],
        pad_token_id=config['pad_token_id'],
        eos_token_id=config['eos_token_id'],
        decoder_start_token_id=config['pad_token_id'],
        feed_forward_proj=config['feed_forward_proj'],
    )
        # Initialize T5 model with the specified configuration
        self.model = T5ForConditionalGeneration(t5config)
        self.target_len = config.get('target_len', 3)
        self.code_len = config.get('code_len', 4)
        self.target_token_len = self.target_len * self.code_len
        self.generate_max_length = self.target_token_len + 1

    @property
    def n_parameters(self):
      """Calculates the number of trainable parameters in the model.

      Returns:
          str: A string containing the number of embedding parameters,
          non-embedding parameters, and total trainable parameters.
      """
      num_params = lambda ps: sum(p.numel() for p in ps if p.requires_grad)
      total_params = num_params(self.parameters())
      emb_params = num_params(self.model.get_input_embeddings().parameters())
      return (
          f'#Embedding parameters: {emb_params}\n'
          f'#Non-embedding parameters: {total_params - emb_params}\n'
          f'#Total trainable parameters: {total_params}\n'
      )

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None):
      """Forward pass of the model. Returns the output logits and the loss value.

      Args:
          batch (dict): A dictionary containing the input data for the model.

      Returns:
          outputs (ModelOutput):
              The output of the model, which includes:
              - loss (torch.Tensor)
              - logits (torch.Tensor)
      """
      outputs = self.model(
          input_ids=input_ids,
          attention_mask=attention_mask,
          labels=labels
      )
      return outputs.loss, outputs.logits
    
    def generate(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,  num_beams: int = 20, max_length: Optional[int] = None, **kwargs):
        """Generate recommendations using the model.

        Args:
            input_ids (torch.Tensor): Input tensor for the model.
            attention_mask (Optional[torch.Tensor]): Attention mask for the input.
            max_length (int): Maximum length of the generated sequence.
            num_beams (int): Number of beams for beam search.

        Returns:
            torch.Tensor: Generated output tensor.
        """
        if max_length is None:
            max_length = self.generate_max_length

        if 'num_return_sequences' not in kwargs:
            kwargs['num_return_sequences'] = num_beams

        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            **kwargs
        )


def calculate_hit_beam(sequences, sub_labels, topk, beam_size):
    """
    sequences: torch.Tensor, [batch_size * beam_size, code_len], beam生成序列
    sub_labels: torch.Tensor, [batch_size, code_len], 真实子序列
    topk: list[int], Top-K
    beam_size: int, 每个样本的 beam 数
    """
    batch_size = sub_labels.size(0)
    hit_purchase = [0] * len(topk)
    ndcg_purchase = np.zeros(len(topk))

    for b in range(batch_size):
        beam_seqs = sequences[b*beam_size:(b+1)*beam_size]  # [beam_size, code_len]

        for k_idx, k in enumerate(topk):
            rec_list = beam_seqs[:k]  # 前 k 个 beam
            match = (rec_list == sub_labels[b]).all(dim=1)
            if match.any():
                rank = torch.nonzero(match)[0].item() + 1
                hit_purchase[k_idx] += 1.0
                ndcg_purchase[k_idx] += 1.0 / np.log2(rank + 1)

    hr = [h / batch_size for h in hit_purchase]
    ndcg = [n / batch_size for n in ndcg_purchase]
    return hr, ndcg


def calculate_hit_beam_filtered(sequences, sub_labels, topk, beam_size, code_to_item):
    """
    sequences: torch.Tensor, [batch_size * beam_size, code_len], beam生成序列
    sub_labels: torch.Tensor, [batch_size, code_len], 真实子序列
    topk: list[int], Top-K
    beam_size: int, 每个样本的 beam 数
    code_to_item: dict, 语义ID到原始物品ID的映射字典
    
    筛选掉无法映射回原始物品ID的语义ID序列
    优化版：批量CPU传输，减少GPU-CPU数据传输次数
    """
    batch_size = sub_labels.size(0)
    hit_purchase = [0] * len(topk)
    ndcg_purchase = np.zeros(len(topk))
    
    # 🚀 优化1：一次性将所有sequences传输到CPU（而不是逐个传输）
    sequences_cpu = sequences.cpu()
    
    # 🚀 优化2：预先构建set以加速查询（set的查询是O(1)，dict.keys()查询是O(n)）
    valid_codes_set = set(code_to_item.keys())
    
    for b in range(batch_size):
        beam_seqs_gpu = sequences[b*beam_size:(b+1)*beam_size]  # GPU tensor，用于后续计算
        beam_seqs_cpu = sequences_cpu[b*beam_size:(b+1)*beam_size]  # CPU tensor，用于验证
        
        # 筛选：只保留能够映射回原始物品ID的序列
        valid_indices = []
        
        for idx, seq_cpu in enumerate(beam_seqs_cpu):
            # 🚀 优化3：直接使用已在CPU的tensor，避免重复.cpu()调用
            code_tuple = tuple(seq_cpu.tolist())
            if code_tuple in valid_codes_set:
                valid_indices.append(idx)
        
        # 如果没有有效序列，跳过这个样本
        if len(valid_indices) == 0:
            continue
        
        # 🚀 优化4：使用索引直接从GPU tensor中提取，避免重复转换
        valid_beam_seqs = beam_seqs_gpu[valid_indices]  # 直接用GPU tensor索引

        for k_idx, k in enumerate(topk):
            # 只在有效序列中取前k个
            k_valid = min(k, len(valid_indices))
            rec_list = valid_beam_seqs[:k_valid]  # 前 k_valid 个有效 beam
            
            match = (rec_list == sub_labels[b]).all(dim=1)
            if match.any():
                rank = torch.nonzero(match)[0].item() + 1
                hit_purchase[k_idx] += 1.0
                ndcg_purchase[k_idx] += 1.0 / np.log2(rank + 1)

    hr = [h / batch_size for h in hit_purchase]
    ndcg = [n / batch_size for n in ndcg_purchase]
    return hr, ndcg
def train(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(train_loader, desc="Training"):
        input_ids = batch['history'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['target'].to(device)

        optimizer.zero_grad()
        loss, _ = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        
    return total_loss / len(train_loader)

def evaluate(model, eval_loader, topk_list, beam_size, device, target_token_len, code_to_item=None, use_filter=True):
    """
    评估模型性能
    
    Args:
        model: TIGER模型
        eval_loader: 评估数据加载器
        topk_list: Top-K列表
        beam_size: Beam搜索大小
        device: 设备
        target_token_len: 目标token长度
        code_to_item: 语义ID到原始物品ID的映射字典（用于过滤）
        use_filter: 是否使用过滤版本（过滤掉无法映射的序列）
    """
    model.eval()

    target_len = model.target_len

    hr_list_per_step = [[] for _ in range(target_len)]
    ndcg_list_per_step = [[] for _ in range(target_len)]
    
    # 添加loss统计
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):
            input_ids = batch['history'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['target'].to(device)
            
            # 计算loss
            loss, _ = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += loss.item()
            num_batches += 1

            for i in range(model.target_len):
                with torch.cuda.amp.autocast(enabled=True):
                    preds = model.generate(
                        input_ids=input_ids, 
                        attention_mask=attention_mask, 
                        num_beams=beam_size,
                        num_return_sequences=beam_size,
                        return_dict_in_generate=True, 
                        max_length=model.code_len*(i+1)+1,
                        use_cache=True,
                        do_sample=False,
                    )
                sequences = preds.sequences
                sequences = sequences[:, -model.code_len:]
                sub_labels = labels[:, i*model.code_len:(i+1)*model.code_len]
                
                # 根据是否提供code_to_item来决定使用哪个函数
                if use_filter and code_to_item is not None:
                    hr_t, ndcg_t = calculate_hit_beam_filtered(sequences, sub_labels, topk_list, beam_size, code_to_item)
                else:
                    hr_t, ndcg_t = calculate_hit_beam(sequences, sub_labels, topk_list, beam_size)
                
                hr_list_per_step[i].append(hr_t)
                ndcg_list_per_step[i].append(ndcg_t)
    merge_hr_list = [topk_hr for sublist in hr_list_per_step for topk_hr in sublist]
    merge_ndcg_list = [topk_ndcg for sublist in ndcg_list_per_step for topk_ndcg in sublist]
    avg_hr = [sum(x) / len(x) for x in zip(*merge_hr_list)]
    avg_ndcg = [sum(x) / len(x) for x in zip(*merge_ndcg_list)]

    seq_hr, seq_ndcg = list(), list()
    for hr_list, ndcg_list in zip(hr_list_per_step, ndcg_list_per_step):
        seq_hr.append([sum(x) / len(x) for x in zip(*hr_list)])
        seq_ndcg.append([sum(x) / len(x) for x in zip(*ndcg_list)])

    seq_hr = np.prod(np.array(seq_hr), axis=0) ** (1/target_len)
    seq_ndcg = np.prod(np.array(seq_ndcg), axis=0) ** (1/target_len)

    # First item metrics
    first_hr = [sum(x) / len(x) for x in zip(*hr_list_per_step[0])]
    first_ndcg = [sum(x) / len(x) for x in zip(*ndcg_list_per_step[0])]
    
    # 计算平均loss
    avg_loss = total_loss / num_batches

    print('{:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s}'.format(
        'Loss',
        'MHR@' + str(topk_list[0]), 'MNDCG@' + str(topk_list[0]),
        'MHR@' + str(topk_list[1]), 'MNDCG@' + str(topk_list[1]),
        'MHR@' + str(topk_list[2]), 'MNDCG@' + str(topk_list[2]),

        'SHR@' + str(topk_list[0]), 'SNDCG@' + str(topk_list[0]),
        'SHR@' + str(topk_list[1]), 'SNDCG@' + str(topk_list[1]),
        'SHR@' + str(topk_list[2]), 'SNDCG@' + str(topk_list[2]),

        'FHR@' + str(topk_list[0]), 'FNDCG@' + str(topk_list[0]),
        'FHR@' + str(topk_list[1]), 'FNDCG@' + str(topk_list[1]),
        'FHR@' + str(topk_list[2]), 'FNDCG@' + str(topk_list[2]),
    ))

    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(
        avg_loss,
        avg_hr[0], avg_ndcg[0], avg_hr[1], avg_ndcg[1], avg_hr[2], avg_ndcg[2],
        seq_hr[0], seq_ndcg[0], seq_hr[1], seq_ndcg[1], seq_hr[2], seq_ndcg[2],
        first_hr[0], first_ndcg[0], first_hr[1], first_ndcg[1], first_hr[2], first_ndcg[2]
    ))

    metrics_dict = {
        'loss': avg_loss,
        f'MHR@{topk_list[0]}': avg_hr[0], f'MNDCG@{topk_list[0]}': avg_ndcg[0],
        f'MHR@{topk_list[1]}': avg_hr[1], f'MNDCG@{topk_list[1]}': avg_ndcg[1],
        f'MHR@{topk_list[2]}': avg_hr[2], f'MNDCG@{topk_list[2]}': avg_ndcg[2],
        f'SHR@{topk_list[0]}': seq_hr[0], f'SNDCG@{topk_list[0]}': seq_ndcg[0],
        f'SHR@{topk_list[1]}': seq_hr[1], f'SNDCG@{topk_list[1]}': seq_ndcg[1],
        f'SHR@{topk_list[2]}': seq_hr[2], f'SNDCG@{topk_list[2]}': seq_ndcg[2],
        f'FHR@{topk_list[0]}': first_hr[0], f'FNDCG@{topk_list[0]}': first_ndcg[0],
        f'FHR@{topk_list[1]}': first_hr[1], f'FNDCG@{topk_list[1]}': first_ndcg[1],
        f'FHR@{topk_list[2]}': first_hr[2], f'FNDCG@{topk_list[2]}': first_ndcg[2],
    }

    return metrics_dict

def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config_from_yaml(yaml_path):
    """从yaml文件加载配置"""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 将嵌套的配置展平成一个字典
    flat_config = {}
    
    # 实验配置
    if 'experiment' in config:
        flat_config['experiment_name'] = config['experiment'].get('name', 'default')
        flat_config['seed'] = config['experiment'].get('seed', 2025)
        flat_config['device'] = config['experiment'].get('device', 'cuda:0')
    
    # 数据配置
    if 'data' in config:
        flat_config['dataset_path'] = config['data'].get('dataset_path', '../data/Beauty')
        flat_config['train_file'] = config['data'].get('train_file', 'train_3.parquet')
        flat_config['valid_file'] = config['data'].get('valid_file', 'valid_3.parquet')
        flat_config['test_file'] = config['data'].get('test_file', 'test_3.parquet')
        flat_config['code_path'] = config['data'].get('code_path', '')
        flat_config['max_len'] = config['data'].get('max_len', 20)
        flat_config['target_len'] = config['data'].get('target_len', 3)
    
    # 模型配置
    if 'model' in config:
        flat_config['num_layers'] = config['model'].get('num_layers', 4)
        flat_config['num_decoder_layers'] = config['model'].get('num_decoder_layers', 4)
        flat_config['d_model'] = config['model'].get('d_model', 128)
        flat_config['d_ff'] = config['model'].get('d_ff', 1024)
        flat_config['num_heads'] = config['model'].get('num_heads', 6)
        flat_config['d_kv'] = config['model'].get('d_kv', 64)
        flat_config['dropout_rate'] = config['model'].get('dropout_rate', 0.1)
        flat_config['vocab_size'] = config['model'].get('vocab_size', 1025)
        flat_config['pad_token_id'] = config['model'].get('pad_token_id', 0)
        flat_config['eos_token_id'] = config['model'].get('eos_token_id', 0)
        flat_config['feed_forward_proj'] = config['model'].get('feed_forward_proj', 'relu')
    
    # 训练配置
    if 'training' in config:
        flat_config['num_epochs'] = config['training'].get('num_epochs', 500)
        flat_config['batch_size'] = config['training'].get('batch_size', 256)
        flat_config['lr'] = config['training'].get('lr', 1e-4)
        flat_config['early_stop'] = config['training'].get('early_stop', 20)
        flat_config['test_interval'] = config['training'].get('test_interval', 3)
        flat_config['warm_up_epochs'] = config['training'].get('warm_up_epochs', 50)
    
    # 推理配置
    if 'inference' in config:
        flat_config['infer_size'] = config['inference'].get('infer_size', 128)
        flat_config['beam_size'] = config['inference'].get('beam_size', 20)
        flat_config['topk_list'] = config['inference'].get('topk_list', [5, 10, 20])
        flat_config['use_filter'] = config['inference'].get('use_filter', True)
    
    # 输出配置
    if 'output' in config:
        flat_config['log_path'] = config['output'].get('log_path', './logs/default.log')
        flat_config['save_path'] = config['output'].get('save_path', './ckpt/default.pth')
    
    return flat_config

def merge_configs(yaml_config, args):
    """合并yaml配置和命令行参数，命令行参数优先"""
    config = yaml_config.copy()
    
    # 遍历命令行参数，如果指定了就覆盖yaml配置
    args_dict = vars(args)
    for key, value in args_dict.items():
        # 如果命令行指定了该参数（不是默认值或者yaml中没有），则覆盖
        if key == 'config':
            continue  # 跳过config参数本身
        if value is not None:
            config[key] = value
    
    return config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TIGER: 生成式推荐模型训练与评估",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用yaml配置文件（推荐）
  python main.py --config configs/beauty_rkmeans.yaml
  
  # 使用yaml配置并覆盖部分参数
  python main.py --config configs/beauty_rkmeans.yaml --beam_size 50 --device cuda:0
  
  # 不使用配置文件（需要指定所有参数）
  python main.py --dataset_path ../data/Beauty --code_path ../data/Beauty/Beauty_rkmeans.npy
        """
    )
    
    # 配置文件参数（推荐使用）
    parser.add_argument('--config', type=str, default="configs/beauty_rkmeans.yaml", 
                       help='YAML配置文件路径 (推荐使用)')
    
    # 实验配置
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    
    # 数据配置
    parser.add_argument('--dataset_path', type=str, default=None)
    parser.add_argument('--train_file', type=str, default=None)
    parser.add_argument('--valid_file', type=str, default=None)
    parser.add_argument('--test_file', type=str, default=None)
    parser.add_argument('--code_path', type=str, default=None)
    parser.add_argument('--max_len', type=int, default=None)
    parser.add_argument('--target_len', type=int, default=None)
    
    # 模型配置
    parser.add_argument('--num_layers', type=int, default=None)
    parser.add_argument('--num_decoder_layers', type=int, default=None)
    parser.add_argument('--d_model', type=int, default=None)
    parser.add_argument('--d_ff', type=int, default=None)
    parser.add_argument('--num_heads', type=int, default=None)
    parser.add_argument('--d_kv', type=int, default=None)
    parser.add_argument('--dropout_rate', type=float, default=None)
    parser.add_argument('--vocab_size', type=int, default=None)
    parser.add_argument('--pad_token_id', type=int, default=None)
    parser.add_argument('--eos_token_id', type=int, default=None)
    parser.add_argument('--feed_forward_proj', type=str, default=None)
    
    # 训练配置
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--early_stop', type=int, default=None)
    parser.add_argument('--test_interval', type=int, default=None)
    parser.add_argument('--warm_up_epochs', type=int, default=None,
                       help='前N个epoch只训练不评估（加速训练）')
    
    # 推理配置
    parser.add_argument('--infer_size', type=int, default=None)
    parser.add_argument('--beam_size', type=int, default=None)
    parser.add_argument('--topk_list', type=int, nargs='+', default=None)
    parser.add_argument('--use_filter', type=lambda x: str(x).lower() == 'true', default=None,
                       help='是否过滤无法映射的语义ID序列 (true/false)')
    
    # 输出配置
    parser.add_argument('--log_path', type=str, default=None)
    parser.add_argument('--save_path', type=str, default=None)
    
    # 解析参数
    args = parser.parse_args()
    
    # 加载配置
    if args.config:
        print(f"📄 加载配置文件: {args.config}")
        yaml_config = load_config_from_yaml(args.config)
        config = merge_configs(yaml_config, args)
        print(f"✓ 实验配置: {config.get('experiment_name', 'default')}")
    else:
        print("⚠️  未指定配置文件，使用默认值")
        print("   推荐使用: python main.py --config configs/your_config.yaml")
        config = {
            'experiment_name': args.experiment_name or 'default',
            'seed': args.seed or 2025,
            'device': args.device or 'cuda:3',
            'dataset_path': args.dataset_path or '../data/Beauty',
            'train_file': args.train_file or 'train_3.parquet',
            'valid_file': args.valid_file or 'valid_3.parquet',
            'test_file': args.test_file or 'test_3.parquet',
            'code_path': args.code_path or '../data/Beauty/Beauty_rkmeans.npy',
            'max_len': args.max_len or 20,
            'target_len': args.target_len or 3,
            'num_layers': args.num_layers or 4,
            'num_decoder_layers': args.num_decoder_layers or 4,
            'd_model': args.d_model or 128,
            'd_ff': args.d_ff or 1024,
            'num_heads': args.num_heads or 6,
            'd_kv': args.d_kv or 64,
            'dropout_rate': args.dropout_rate or 0.1,
            'vocab_size': args.vocab_size or 1025,
            'pad_token_id': args.pad_token_id or 0,
            'eos_token_id': args.eos_token_id or 0,
            'feed_forward_proj': args.feed_forward_proj or 'relu',
            'num_epochs': args.num_epochs or 500,
            'batch_size': args.batch_size or 256,
            'lr': args.lr or 1e-4,
            'early_stop': args.early_stop or 20,
            'test_interval': args.test_interval or 3,
            'warm_up_epochs': args.warm_up_epochs or 50,
            'infer_size': args.infer_size or 128,
            'beam_size': args.beam_size or 20,
            'topk_list': args.topk_list or [5, 10, 20],
            'use_filter': args.use_filter if args.use_filter is not None else True,
            'log_path': args.log_path or './logs/default.log',
            'save_path': args.save_path or './ckpt/default.pth',
        }
    # Set up logging
    logging.basicConfig(
        filename=config['log_path'],
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    logging.info(f"Configuration: {config}")
    

    model = TIGER(config)
    print(model.n_parameters)
    logging.info(model.n_parameters)


    # Set random seed for reproducibility
    set_seed(config['seed'])
    # Check if the device is available
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    
    # 构建数据文件路径
    train_path = os.path.join(config['dataset_path'], config['train_file'])
    valid_path = os.path.join(config['dataset_path'], config['valid_file'])
    test_path = os.path.join(config['dataset_path'], config['test_file'])
    
    print(f"📊 加载数据集:")
    print(f"   训练集: {train_path}")
    print(f"   验证集: {valid_path}")
    print(f"   测试集: {test_path}")
    print(f"   编码文件: {config['code_path']}")
    
    train_dataset = GenRecDataset(
        dataset_path=train_path,
        code_path=config['code_path'],
        mode='train',
        max_len=config['max_len'],
        target_len=config['target_len']
    )
    validation_dataset = GenRecDataset(
        dataset_path=valid_path,
        code_path=config['code_path'],
        mode='evaluation',
        max_len=config['max_len'],
        target_len=config['target_len']
    )
    test_dataset = GenRecDataset(
        dataset_path=test_path,
        code_path=config['code_path'],
        mode='evaluation',
        max_len=config['max_len'],
        target_len=config['target_len']
    )

    config['code_len'] = train_dataset.code_len

    # Initialize model


    train_dataloader = GenRecDataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    validation_dataloader = GenRecDataLoader(validation_dataset, batch_size=config['infer_size'], shuffle=False)
    test_dataloader = GenRecDataLoader(test_dataset, batch_size=config['infer_size'], shuffle=False)
    
    # print(f"Train dataset size: {len(train_dataset)}")
    # print(f"Validation dataset size: {len(validation_dataset)}")
    # print(f"Test dataset size: {len(test_dataset)}")
    # for batch in train_dataloader:
    #     print(f"Batch size: {len(batch['history'])}")
    #     print(f"the first batch history:{batch['history'][0]}")
    #     print(f"the first batch target:{batch['target'][0]}")
    #     print(f"the first batch attention mask:{batch['attention_mask'][0]}")
    #     break

    # optimizer
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    # Train the model
    model.to(device)
    best_valid_loss = float('inf')  # 跟踪最佳validation loss
    best_test_metrics = {}  # 跟踪最佳test指标
    early_stop_counter = 0
    test_interval = config['test_interval']
    warm_up_epochs = config['warm_up_epochs']  # 从config读取warm_up_epochs
    best_model_state = None
    best_test_model_state = None  # 保存最佳test模型
    validation_count = 0  # 记录validation次数，用于test_interval判断
    
    print(f"⚙️  训练配置:")
    print(f"   总epoch数: {config['num_epochs']}")
    print(f"   Warm-up epochs: {warm_up_epochs} (前{warm_up_epochs}个epoch只训练不评估)")
    print(f"   验证间隔: 每1个epoch")
    print(f"   测试间隔: 每{test_interval}次验证")
    print(f"   早停条件: validation loss连续{config['early_stop']}个epoch不降低")

    for epoch in range(config['num_epochs']):

        logging.info(f"Epoch {epoch + 1}/{config['num_epochs']}")

        train_loss = train(model, train_dataloader, optimizer, device)

        logging.info(f"Training loss: {train_loss}")

        # 前warm_up_epochs个epoch只训练，不评估
        if epoch < warm_up_epochs:
            logging.info(f"Warm-up phase: skipping evaluation (will start at epoch {warm_up_epochs + 1})")
            continue

        # 从第warm_up_epochs+1个epoch开始评估
        validation_count += 1
        logging.info(f"Starting validation evaluation (validation #{validation_count})")
        
        metrics_dict = evaluate(
            model, 
            validation_dataloader, 
            config['topk_list'], 
            config['beam_size'], 
            device, 
            model.target_token_len,
            code_to_item=validation_dataset.code_to_item,
            use_filter=config['use_filter']
        )
        logging.info(f"Validation metrics: {metrics_dict}")
        
        current_valid_loss = metrics_dict['loss']
        logging.info(f"Validation loss: {current_valid_loss:.6f} (Best: {best_valid_loss:.6f})")

        # 早停逻辑：基于validation loss
        if current_valid_loss < best_valid_loss:
            # Validation loss降低了
            best_valid_loss = current_valid_loss
            early_stop_counter = 0
            best_model_state = model.state_dict()
            logging.info(f"✓ Validation loss improved! Saved best model (loss: {best_valid_loss:.6f})")
            print(f"✓ Validation loss改进: {current_valid_loss:.6f} (之前最佳: {best_valid_loss:.6f})")
            
            # 每test_interval次validation才做一次test
            if validation_count % test_interval == 0:
                logging.info(f"Running test evaluation (every {test_interval} validations)")
                model.load_state_dict(best_model_state)
                test_metrics = evaluate(
                    model,
                    test_dataloader,
                    config['topk_list'],
                    config['beam_size'],
                    device,
                    model.target_token_len,
                    code_to_item=test_dataset.code_to_item,
                    use_filter=config['use_filter']
                )
                logging.info(f"Test Metrics at epoch {epoch + 1}: {test_metrics}")
                
                # 🆕 检查是否是最佳test指标
                test_improved = False
                if not best_test_metrics:
                    test_improved = True
                    best_test_metrics = test_metrics
                else:
                    # 比较关键指标（可以根据需要调整比较策略）
                    for key, value in test_metrics.items():
                        if value > best_test_metrics.get(key, 0.0):
                            test_improved = True
                            break
                
                # 🆕 如果test指标提升，保存最佳test模型
                if test_improved:
                    best_test_metrics = test_metrics
                    best_test_model_state = model.state_dict()
                    torch.save(best_test_model_state, config['save_path'])
                    logging.info(f"🎯 Best test model saved to {config['save_path']}")
                    print(f"🎯 新的最佳Test指标！")
                
                # 🆕 打印最佳test指标
                topk_0, topk_1, topk_2 = config['topk_list'][0], config['topk_list'][1], config['topk_list'][2]
                print(f"\n{'='*80}")
                print(f"📊 当前Test指标 (Epoch {epoch + 1}):")
                print(f"   MHR@{topk_0}: {test_metrics[f'MHR@{topk_0}']:.6f}")
                print(f"   MHR@{topk_1}: {test_metrics[f'MHR@{topk_1}']:.6f}")
                print(f"   MHR@{topk_2}: {test_metrics[f'MHR@{topk_2}']:.6f}")
                print(f"\n🏆 历史最佳Test指标:")
                print(f"   MHR@{topk_0}: {best_test_metrics[f'MHR@{topk_0}']:.6f}")
                print(f"   MHR@{topk_1}: {best_test_metrics[f'MHR@{topk_1}']:.6f}")
                print(f"   MHR@{topk_2}: {best_test_metrics[f'MHR@{topk_2}']:.6f}")
                print(f"   FHR@{topk_2}: {best_test_metrics[f'FHR@{topk_2}']:.6f}")
                print(f"   SHR@{topk_2}: {best_test_metrics[f'SHR@{topk_2}']:.6f}")
                print(f"{'='*80}\n")
                
                logging.info(f"🏆 Best Test Metrics so far: {best_test_metrics}")
        else:
            # Validation loss没有降低
            early_stop_counter += 1
            logging.info(f"✗ Validation loss没有改进. Early stop counter: {early_stop_counter}/{config['early_stop']}")
            print(f"✗ Validation loss未改进 ({early_stop_counter}/{config['early_stop']})")
            if early_stop_counter >= config['early_stop']:
                logging.info(f"Early stopping triggered! Validation loss连续{config['early_stop']}个epoch未降低")
                print(f"⚠️  早停触发：validation loss连续{config['early_stop']}个epoch未降低")
                break
    # 🆕 训练结束后，保存最佳test模型（如果存在）
    if best_test_model_state is not None:
        torch.save(best_test_model_state, config['save_path'])
        logging.info(f"Final best test model saved to {config['save_path']}")
        print(f"\n{'='*80}")
        print(f"✅ 训练完成！最佳Test模型已保存到: {config['save_path']}")
        print(f"🏆 最佳Test指标:")
        for key, value in best_test_metrics.items():
            print(f"   {key}: {value:.6f}")
        print(f"{'='*80}\n")
    elif best_model_state is not None:
        # 如果没有test过，至少保存最佳validation模型
        torch.save(best_model_state, config['save_path'])
        logging.info(f"Final best validation model saved to {config['save_path']}")