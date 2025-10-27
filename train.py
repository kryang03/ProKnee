import torch
import torch.optim as optim
import torch.nn as nn
from FiLM.film_network import FiLMNetwork
from data_loader import get_data_loader
import os

def train():
    """
    Main training loop for the FiLM-based impedance parameter estimator.
    """
    # --- 1. Hyperparameters and Configuration ---
    # Dataset configuration
    # IMPORTANT: Update this path to your actual dataset location
    DATASET_ROOT = "E:\\文档\\北大\\实验室\\Tmech2025TerrainParameterization\\Stair_climbing_gait_dataset_lower_limb_biomechanics" 
    if not os.path.isdir(DATASET_ROOT):
        raise FileNotFoundError(f"Dataset root directory not found at: {DATASET_ROOT}\nPlease update the DATASET_ROOT variable in train.py.")
        
    # Using a subset of subjects for faster training/demonstration
    # Use all available subjects for final training: ['AB01', 'AB02', ..., 'AB10']
    SUBJECTS_TO_USE = ['AB01', 'AB02', 'AB03'] 

    # Model configuration
    input_dim = 5          # Dimension of the main input: [phase, knee_angle, ankle_angle, knee_vel, ankle_vel]
    condition_dim = 1      # Dimension of the condition: [stair_height]
    output_dim = 2         # Dimension of the output: [knee_moment, ankle_moment]
    film_feature_dims = [128, 256] # Number of features in the layers to be modulated
    learning_rate = 0.001
    num_epochs = 20 # Reduced for quicker demonstration
    batch_size = 64

    # Check for GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 2. Model, Loss, and Optimizer ---
    # Instantiate the complete FiLM model
    model = FiLMNetwork(
        input_dim=input_dim,
        condition_dim=condition_dim,
        output_dim=output_dim,
        film_feature_dims=film_feature_dims
    ).to(device)

    # Loss function (Mean Squared Error is common for regression)
    criterion = nn.MSELoss()

    # Optimizer (Adam is a good default choice)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --- 3. Data Loading ---
    try:
        data_loader = get_data_loader(root_dir=DATASET_ROOT, subjects=SUBJECTS_TO_USE, batch_size=batch_size)
    except ValueError as e:
        print(e)
        return # Exit if dataset is empty

    # --- 4. Training Loop ---
    print("Starting training...")
    for epoch in range(num_epochs):
        total_loss = 0
        for i, (main_input, condition_input, target_output) in enumerate(data_loader):
            # Move data to the selected device
            main_input = main_input.to(device)
            condition_input = condition_input.to(device)
            target_output = target_output.to(device)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass: get model predictions
            predicted_output = model(main_input, condition_input)

            # Calculate the loss
            loss = criterion(predicted_output, target_output)

            # Backward pass: compute gradients
            loss.backward()

            # Update the model weights
            optimizer.step()

            total_loss += loss.item()
            
            if (i + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(data_loader)}], Loss: {loss.item():.4f}")


        avg_loss = total_loss / len(data_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}")

    print("Training finished.")

    # --- 5. Save the Trained Model ---
    # It's good practice to save the model's state_dict
    torch.save(model.state_dict(), "film_moment_estimator.pth")
    print("Model saved to film_moment_estimator.pth")

    # --- 6. Example of Inference ---
    # Demonstrate how to use the trained model for a new terrain condition
    print("\n--- Inference Example ---")
    model.eval() # Set the model to evaluation mode
    with torch.no_grad(): # No need to track gradients for inference
        # Example: A new stair height (e.g., 18 cm)
        new_stair_height = torch.tensor([[18.0]], device=device, dtype=torch.float32)

        # A typical prosthesis state input at mid-swing (phase=0.5)
        example_main_input = torch.tensor([[0.5, 45.0, -10.0, 20.0, -5.0]], device=device, dtype=torch.float32)

        # Get the estimated joint moments
        estimated_moments = model(example_main_input, new_stair_height)
        
        print(f"For a stair height of {new_stair_height.item():.1f} cm,")
        print(f"Estimated Moments (Knee, Ankle): {estimated_moments.cpu().numpy().flatten()}")


if __name__ == "__main__":
    # Note: If you see an error like "ModuleNotFoundError: No module named 'pandas'",
    # you need to install the dependencies. Open your terminal and run:
    # pip install -r requirements.txt
    train()
