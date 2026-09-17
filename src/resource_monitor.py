import os
import time
import json
import torch
import config as cfg
from lightning.pytorch.callbacks import Callback

class ResourceMonitorCallback(Callback):
    def __init__(self, output_file="training_metrics.json"):
        super().__init__()
        self.output_file = output_file
        self.epoch_start_time = 0.0
        self.epoch_times = []
        
        self.gpu_mem_allocated = []  # in GB
        self.gpu_mem_reserved = []   # in GB
        
        self.train_start_time = 0.0
        self.train_end_time = 0.0
        
    def on_train_start(self, trainer, pl_module):
        self.train_start_time = time.time()
        # Reset peak GPU memory stats to get accurate peak usage for this training run
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            
    def on_train_end(self, trainer, pl_module):
        self.train_end_time = time.time()
        total_time = self.train_end_time - self.train_start_time
        
        # Calculate summaries
        avg_epoch_time = sum(self.epoch_times) / len(self.epoch_times) if self.epoch_times else 0.0
        
        metrics = {
            "experiment_name": cfg.get_experiment_name() if hasattr(cfg, "get_experiment_name") else "pcb_training",
            "total_training_time_sec": total_time,
            "total_training_time_min": total_time / 60.0,
            "avg_epoch_time_sec": avg_epoch_time,
            "epochs_completed": len(self.epoch_times),
        }
        
        if torch.cuda.is_available():
            max_gpu_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB
            max_gpu_res = torch.cuda.max_memory_reserved() / (1024 ** 3)   # GB
            avg_gpu_alloc = sum(self.gpu_mem_allocated) / len(self.gpu_mem_allocated) if self.gpu_mem_allocated else 0.0
            
            metrics.update({
                "gpu_max_allocated_gb": max_gpu_alloc,
                "gpu_max_reserved_gb": max_gpu_res,
                "gpu_avg_allocated_gb": avg_gpu_alloc,
                "gpu_available": True,
                "gpu_device_name": torch.cuda.get_device_name(0)
            })
        else:
            metrics.update({
                "gpu_available": False
            })

        # Collect final validation metrics if available
        val_iou = trainer.callback_metrics.get("val_iou")
        if val_iou is not None:
            metrics["final_val_iou"] = float(val_iou.item() if hasattr(val_iou, "item") else val_iou)
        val_recall = trainer.callback_metrics.get("val_defect_recall")
        if val_recall is not None:
            metrics["final_defect_recall"] = float(val_recall.item() if hasattr(val_recall, "item") else val_recall)
        val_precision = trainer.callback_metrics.get("val_defect_precision")
        if val_precision is not None:
            metrics["final_defect_precision"] = float(val_precision.item() if hasattr(val_precision, "item") else val_precision)
        val_f1 = trainer.callback_metrics.get("val_defect_f1")
        if val_f1 is not None:
            metrics["final_defect_f1"] = float(val_f1.item() if hasattr(val_f1, "item") else val_f1)
        val_cls_recall = trainer.callback_metrics.get("val_class_recall")
        if val_cls_recall is not None:
            metrics["final_class_recall"] = float(val_cls_recall.item() if hasattr(val_cls_recall, "item") else val_cls_recall)
        val_cls_precision = trainer.callback_metrics.get("val_class_precision")
        if val_cls_precision is not None:
            metrics["final_class_precision"] = float(val_cls_precision.item() if hasattr(val_cls_precision, "item") else val_cls_precision)
        val_cls_f1 = trainer.callback_metrics.get("val_class_f1")
        if val_cls_f1 is not None:
            metrics["final_class_f1"] = float(val_cls_f1.item() if hasattr(val_cls_f1, "item") else val_cls_f1)
            
        # Print report
        print("\n" + "="*55)
        print("          TRAINING PERFORMANCE & VRAM REPORT          ")
        print("="*55)
        print(f"Experiment:              {metrics['experiment_name']}")
        print(f"Total Training Time:     {metrics['total_training_time_min']:.2f} minutes ({metrics['total_training_time_sec']:.1f} s)")
        print(f"Average Epoch Time:      {metrics['avg_epoch_time_sec']:.2f} s")
        print(f"Epochs Completed:        {metrics['epochs_completed']}")
        if "final_val_iou" in metrics:
            print(f"Final Val IoU:           {metrics['final_val_iou']:.4f}")
        if "final_defect_recall" in metrics:
            print(f"Final Defect Recall:     {metrics['final_defect_recall']*100:.1f}%")
        if "final_defect_precision" in metrics:
            print(f"Final Defect Precision:  {metrics['final_defect_precision']*100:.1f}%")
        if "final_defect_f1" in metrics:
            print(f"Final Defect F1 (Det):   {metrics['final_defect_f1']:.4f}")
        if "final_class_f1" in metrics:
            print(f"Final Class F1 (Cls):    {metrics['final_class_f1']:.4f}")
        if metrics['gpu_available']:
            print(f"GPU Device:              {metrics['gpu_device_name']}")
            print(f"GPU Peak Allocated Mem:  {metrics['gpu_max_allocated_gb']:.2f} GB")
            print(f"GPU Peak Reserved Mem:   {metrics['gpu_max_reserved_gb']:.2f} GB")
            print(f"GPU Avg Allocated Mem:   {metrics['gpu_avg_allocated_gb']:.2f} GB")
        else:
            print("GPU:                     Not Used / Not Available")
        print("="*55 + "\n")
        
        # Save to file (append or save into a history list)
        history = []
        if os.path.exists(self.output_file):
            try:
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                    if not isinstance(history, list):
                        history = [history]
            except Exception:
                pass
                
        history.append(metrics)
        
        try:
            with open(self.output_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=4)
            print(f"Metrics saved to {self.output_file}")
        except Exception as e:
            print(f"Failed to save metrics to {self.output_file}: {e}")
            
    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
    def on_train_epoch_end(self, trainer, pl_module):
        epoch_elapsed = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_elapsed)
        
        # Log epoch duration to TensorBoard & ProgBar
        pl_module.log("epoch_time_sec", epoch_elapsed, on_step=False, on_epoch=True, prog_bar=True)
        
        # Measure and log GPU peak VRAM during the epoch
        if torch.cuda.is_available():
            gpu_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)  # Peak Allocated GB
            gpu_res = torch.cuda.max_memory_reserved() / (1024 ** 3)   # Peak Reserved GB
            self.gpu_mem_allocated.append(gpu_alloc)
            self.gpu_mem_reserved.append(gpu_res)
            
            # Log VRAM to TensorBoard (hidden from console progress bar)
            pl_module.log("gpu_allocated_gb", gpu_alloc, on_step=False, on_epoch=True, prog_bar=False)
            pl_module.log("gpu_reserved_gb", gpu_res, on_step=False, on_epoch=True, prog_bar=False)
