

import wandb

# Start a W&B Run with wandb.init
wandb.login(key = "ebdd2f8ff7c1affb194c37e16f7c4ea48cb3b140")
run = wandb.init(project="wandb_init_test")

# Save model inputs and hyperparameters in a wandb.config object
config = run.config
config.learning_rate = 0.01

# Model training code here ...

# Log metrics over time to visualize performance with wandb.log
for i in range(10):
    run.log({"loss": i})

# Mark the run as finished, and finish uploading all data
run.finish()