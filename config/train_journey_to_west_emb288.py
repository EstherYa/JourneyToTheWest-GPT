# JourneyToTheWest-GPT
# Character-level Chinese language model

# Dataset
dataset = "journey_to_west"
out_dir = "outputs/journey_to_west_emb288"
init_from = "scratch"

# Model architecture
n_layer = 6
n_head = 6
n_embd = 288
block_size = 128
dropout = 0.2

# Training configuration
batch_size = 16
gradient_accumulation_steps = 1
max_iters = 5000

# Learning rate
learning_rate = 1e-3
min_lr = 1e-4
warmup_iters = 100
lr_decay_iters = 5000
beta2 = 0.99

# Evaluation and logging
eval_interval = 250
eval_iters = 50
log_interval = 100
always_save_checkpoint = False
wandb_log = False

# Apple Silicon
device = "mps"
dtype = "float32"
compile = False