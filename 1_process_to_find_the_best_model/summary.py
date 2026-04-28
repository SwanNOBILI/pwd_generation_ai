import os
import json
import pandas as pd

################################################################## 
##################################################################
# Get the best Model(s)
def sort_key(row):
    if pd.notna(row.get("recall")):
        return (1, row["recall"])       # maximum "recall"
    else:
        return (0, -row["best_loss"])   # minimum "best_loss"
################################################################## 
##################################################################
# Create all the "summary_files" with the useful information from models
def create_summary_files(path="1_process_to_find_the_best_model", n_best=3):
    folders = [name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))]
    for k, folder in enumerate(folders):
        save_n_best = n_best
        folder_path = os.path.join(path, folder)
        losses_dir = os.path.join(folder_path, "losses")
        results_dir = os.path.join(folder_path, "results")
        losses_files = {f for f in os.listdir(losses_dir) if f.endswith(".json")}
        results_files = [f for f in os.listdir(results_dir) if f.endswith(".json")] if os.path.exists(results_dir) else []
        # Load "loss"
        losses_data = {}
        for filename in losses_files:
            model_file = filename[:-5]  # Remove ".json"
            with open(os.path.join(losses_dir, filename), 'r') as f:
                losses_data[model_file] = json.load(f)
        combined_data = []
        # Associate each file from "loss" & "results"
        for filename in results_files:
            if "_eval-" in filename:
                model_file = filename.split("_eval-")[0]
            else:
                model_file = filename[:-5]
            if model_file in losses_data:
                try:
                    with open(os.path.join(results_dir, filename), 'r') as f:
                        result_data = json.load(f)
                    loss_data = losses_data[model_file]
                    combined_data.append({
                        "model_name": result_data.get("model_name", model_file),
                        "best_epoch": loss_data.get("best_epoch"),
                        "best_loss": loss_data.get("best_loss"),
                        "accuracy": result_data.get("accuracy"),
                        "recall": result_data.get("recall"),
                        "result_file": filename
                    })
                except Exception as e:
                    print(f"[Error] {filename} : {e}")
        # Add "results" from the model
        result_model_filees = {f.split("_eval-")[0] for f in results_files if "_eval-" in f}
        missing_results = losses_data.keys() - result_model_filees
        for model_file in missing_results:
            loss_data = losses_data[model_file]
            combined_data.append({
                "model_name": model_file,
                "best_epoch": loss_data.get("best_epoch"),
                "best_loss": loss_data.get("best_loss")
            })
        df = pd.json_normalize(combined_data)
        # Chose "save_n_best" Model(s) (depending on "recall" or "loss")
        sorted_models = sorted(df.to_dict(orient="records"), key=sort_key, reverse=True)
        # If we are doing the summary of the 1st or 4th step, we simply want the best Model
        if k == 0 or k == 3:
            save_n_best = 1
        top_n = sorted_models[:save_n_best]
        # Save in .txt file
        with open(f"{folder_path}_summary.txt", "w", encoding="utf-8") as f:
            # Save best Models
            if save_n_best == 1:
                f.write(f"##################################################### Best Model #####################################################")
            else:
                f.write(f"#################################################### Best {save_n_best} Models ####################################################")
            for i, row in enumerate(top_n, 1):
                f.write(f"\n----------------------- Model  n°{i} -----------------------\n")
                for col, val in row.items():
                    f.write(f"{col}: {val}\n")
            if len(top_n) == 0:
                f.write("\n")
            f.write(f"######################################################################################################################\n\n\n")

            # Save all Models
            f.write(f"##################################################### All Models #####################################################\n")
            if len(top_n) != 0:
                f.write(df.to_string(index=False))
                f.write("\n")
            f.write(f"######################################################################################################################")
################################################################## 
##################################################################

################################################################## 
##################################################################
if __name__ == "__main__":
    create_summary_files()
################################################################## 
##################################################################