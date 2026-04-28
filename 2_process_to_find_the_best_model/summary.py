import os
import json
import pandas as pd

################################################################## 
##################################################################
# My Sort
def sort_key(row, results_exist):
    if results_exist:
        # Si results.json existe, on trie selon "recall"
        return row.get("recall", -1) or -1  # met -1 si None ou manquant
    else:
        # Sinon on trie selon "best_recall"
        return row.get("best_recall", -1) or -1  # met -1 si None ou manquant
################################################################## 
##################################################################
# Create all the "summary_files" with the useful information from models
def create_summary_files(path="2_process_to_find_the_best_model"):
    folders = [name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))]
    for k, folder in enumerate(folders):
        n_best = 1
        # The folder number(s) for which we want several best Models
        if k == 0:
            n_best = 3
        folder_path = os.path.join(path, folder)
        losses_dir = os.path.join(folder_path, "losses")
        results_dir = os.path.join(folder_path, "results")
        results_exist = os.path.exists(results_dir)
        losses_files = {f for f in os.listdir(losses_dir) if f.endswith(".json")}
        results_files = [f for f in os.listdir(results_dir) if f.endswith(".json")] if results_exist else []
        # Load "losses"
        losses_data = {}
        for filename in losses_files:
            model_file = filename[:-5]
            with open(os.path.join(losses_dir, filename), 'r') as f:
                losses_data[model_file] = json.load(f)
        combined_data = []
        # If there are files in "results" folder
        if results_exist and len(results_files) > 0:
            for filename in results_files:
                if "_test-" in filename:
                    model_file = filename.split("_test-")[0]
                else:
                    model_file = filename[:-5]      # delete ".json"
                if model_file in losses_data:
                    try:
                        with open(os.path.join(results_dir, filename), 'r') as f:
                            result_data = json.load(f)
                        loss_data = losses_data[model_file]
                        combined_data.append({
                            "model_name": result_data.get("model_name", model_file),
                            "best_epoch": loss_data.get("best_epoch"),
                            "best_recall": loss_data.get("best_recall"),
                            "accuracy": result_data.get("accuracy"),
                            "recall": result_data.get("recall"),
                            "result_file": filename})
                    except Exception as e:
                        print(f"[Error] {filename} : {e}")
        else:
            for model_file, loss_data in losses_data.items():
                combined_data.append({
                    "model_name": model_file,
                    "best_epoch": loss_data.get("best_epoch"),
                    "best_recall": loss_data.get("best_recall")})
        df = pd.json_normalize(combined_data)
        # Sort correctly
        sorted_models = sorted(df.to_dict(orient="records"), key=lambda row: sort_key(row, results_exist), reverse=True)
        top_n = sorted_models[:n_best]
        # Save in .txt file
        with open(f"{folder_path}_summary.txt", "w", encoding="utf-8") as f:
            # Top N models
            if n_best == 1:
                f.write(f"##################################################### Best Model #####################################################")
            else:
                f.write(f"#################################################### Best {n_best} Models ####################################################")
            for i, row in enumerate(top_n, 1):
                f.write(f"\n----------------------- Model  n°{i} -----------------------\n")
                for col, val in row.items():
                    f.write(f"{col}: {val}\n")
            if len(top_n) == 0:
                f.write("\n")
            # Save all Models
            f.write(f"######################################################################################################################\n\n\n")
            f.write(f"##################################################### All Models #####################################################\n")
            if len(df) > 0:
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