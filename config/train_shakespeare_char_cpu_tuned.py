# train a stronger shakespeare char model that still runs comfortably on CPU

out_dir = 'out-shakespeare-char-cpu-tuned'
eval_interval = 500
eval_iters = 40
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'shakespeare-char'
wandb_run_name = 'cpu-tuned'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 16
block_size = 128

# a larger model than the README CPU baseline, but still light enough for laptops
n_layer = 6
n_head = 6
n_embd = 192
dropout = 0.1

learning_rate = 1e-3
max_iters = 4000
lr_decay_iters = 4000
min_lr = 1e-4
beta2 = 0.99

warmup_iters = 100

device = 'cpu'
dtype = 'float32'
compile = False
