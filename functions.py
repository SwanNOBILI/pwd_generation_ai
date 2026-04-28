import os
import json
import random
import string
os.system("cls" if os.name == "nt" else "clear")    # Clear Terminal
import parser as par
import models as mod
import matplotlib.pyplot as plt
import time

####################################################################################################################################
########################################################## FILE MANAGING ###########################################################
####################################################################################################################################
# Read a file and split into lines (ignore Unknown characters)
def readLines(filename, vocab, show=False):
    with open(filename, encoding="utf-8") as f:
        ignored_lines_count = 0
        valid_lines = set()
        for line in f:
            line = line.strip()
            if all(c in vocab for c in line):
                valid_lines.add(line)
            elif show:
                ignored_lines_count += 1
        if show:
            total = len(valid_lines) + ignored_lines_count
            percentage = (100 * ignored_lines_count / total) if total > 0 else 0
            print(f"{ignored_lines_count} ({percentage:.2f}%) ignored lines\n")
        return valid_lines
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################

####################################################################################################################################
############################################################## PLOTS ###############################################################
####################################################################################################################################
# Make a Plot of the selected Model
def show_loss(file):
    if os.path.exists(file):
        with open(file, "r") as f:
            json_content = json.load(f)
            training_time = json_content.get("training_time")
            best_epoch = json_content.get("best_epoch")
            best_recall = json_content.get("best_recall")
            epochs = json_content.get("epochs")
            losses = json_content.get("losses")
        plt.figure(figsize=(10, 6)); plt.plot(epochs, losses, color="gray")
        # Indicate the best_epoch & associated loss
        plt.scatter([best_epoch], [losses[best_epoch]], color="green")
        plt.annotate(f"{best_recall:.4f}", (best_epoch, losses[best_epoch]), textcoords="offset points", xytext=(0,10), ha="center", color="green", fontsize=9)
        plt.title(f"Average Loss per Epoch ({training_time:.0f} seconds) with a best recall of {best_recall}%")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(True); plt.show()
    else:
        print(f"File \"{file}\" not found")
##################################################################
##################################################################
# Show performances comparison between different models
def compare_model_results(save_folder = "results/"):
    from pandas import DataFrame
    from math import ceil
    from numpy import ndarray
    data = []
    for filename in os.listdir(save_folder):
        if filename.endswith(".json"):
            file_path = os.path.join(save_folder, filename)
            with open(file_path, "r") as file:
                json_data = json.load(file)
                data.append(json_data)
    df = DataFrame(data)     # Panda DataFrame
    df = df.sort_values(by=["n_generated", "model_name"])
    # n_generated unique values
    unique_n_generated = sorted(df["n_generated"].unique())
    n_plots = len(unique_n_generated)
    # Maximum of 3 coloumns per row
    max_cols = 3
    n_cols = min(n_plots, max_cols)
    n_rows = ceil(n_plots / max_cols)
    # model_name unique values (used to make x-values shorter) -> model_names to index
    unique_model_names = sorted(df["model_name"].unique())
    df["model_index"] = df["model_name"].apply(lambda name: unique_model_names.index(name))
    # Create a figure with several subplots if needed
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 6 * n_rows), sharey=True)
    if isinstance(axes, ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]
    for i, n_gen in enumerate(unique_n_generated):
        subset = df[df["n_generated"] == n_gen].copy()
        subset = subset.sort_values(by="model_index")
        subset["label"] = subset["model_index"].astype(str)     # Use index as label
        # Print the "index" for which the "model_name" is associated
        subset.set_index("label")[["accuracy", "recall"]].plot(kind="bar", ax=axes[i], title=f"{n_gen} passwords generated")
        axes[i].set_xlabel("Model(n°)", fontweight="bold", fontsize=12)
        axes[i].set_ylabel("Percentage(%)", fontweight="bold", fontsize=13)
        axes[i].tick_params(axis="x", rotation=0)
    # Delete useless axes if there are some
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    legend_text = "\n".join([f"{idx} → {name}" for idx, name in enumerate(unique_model_names)])
    fig.text(0.01, 0.01, legend_text, ha="left", va="bottom", fontsize=8, bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.5")    )
    plt.suptitle("Accuracy and Recall Comparison per Number of Generated Passwords", fontweight="bold", fontsize=16, color="red")
    plt.subplots_adjust(top=0.9, hspace=0.4)
    plt.show()
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################

####################################################################################################################################
######################################################### MANAGING ARRAYS ##########################################################
####################################################################################################################################
def inputTensor(line, vocab):
    indexes = [vocab.find(character) for character in line]
    return mod.torch.tensor(indexes, dtype=mod.torch.long).to(mod.device)
##################################################################
##################################################################
# LongTensor of second character to end (EndOfSequence) for target
def targetTensor(line, vocab, eos_idx):
    character_indexes = [vocab.find(line[li]) for li in range(1, len(line))]
    character_indexes.append(eos_idx)  # EOS token
    return mod.torch.LongTensor(character_indexes).to(mod.device)
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################

####################################################################################################################################
######################################################### MANAGING MODELS ##########################################################
####################################################################################################################################
# Make a Forward & Backward propagation of the Model
def propagation(decoder, optimizer, criterion, input_batch, target_batch):
    target_batch = target_batch.unsqueeze(-1)
    batch_size = input_batch.size(0)
    hidden = decoder.init_hidden(batch_size)
    # Forward propagation
    optimizer.zero_grad()
    output, hidden = decoder(input_batch, hidden)
    loss = criterion(output.view(-1, decoder.output_size), target_batch.view(-1))
    # Backward propagation
    loss.backward()
    optimizer.step()
    return (loss.item() / batch_size)
##################################################################
##################################################################
# Generate one "password"
def get_password(decoder, vocabulary, eos_idx, starting_characters, temperature = 1., max_len = 20):
    # Initialize the input_sequence that contains the current password sequence (converted in int) to generate the next char
    input_sequence = inputTensor(starting_characters, vocabulary).unsqueeze(0)  # input_sequence (1, seq_length)
    hidden = decoder.init_hidden(1)
    password = starting_characters
    # One character at a time (stop if next_char_idx == eos_idx or max_len reached)
    for _ in range(max_len):
        output, hidden = decoder(input_sequence, hidden)  # output (1, seq_length, output_size)
        # Get one of the highest probable next character (random using torch)
        #next_char_idx = output[:, -1, :].topk(1)[1].item()  # Get the index of the top prediction for the last time step
        probabilities = mod.torch.nn.functional.softmax((output[:, -1, :]/temperature), dim=-1)
        next_char_idx = mod.torch.multinomial(probabilities, num_samples=1).item()
        # If the character is the EOS token, stop the password generation
        if next_char_idx == eos_idx:
            break
        predicted_char = vocabulary[next_char_idx]
        password += predicted_char
        # Update the input_sequence
        input_sequence = mod.torch.cat([input_sequence, mod.torch.tensor([[next_char_idx]], device=mod.device)], dim=1) # input_sequence (1, seq_length+1)
    return password
##################################################################
##################################################################
# Generate several passwords (without duplicate)
def generate_passwords(decoder, vocabulary, eos_idx, temperature = 1.0, n_passwords_to_generate = 10**3, n_debugs = 10):
    first_char_frequences = get_first_char_frequences(vocabulary); generated_set = set(); len_generated_set = 0
    init_temp = temperature
    if n_debugs > 0:
        idx_debugs = set(i*n_passwords_to_generate//n_debugs for i in range(1, n_debugs + 1))
        start_time = time.time(); print("----------------------------------------------------")
        print("                Password Generation")
    while len_generated_set < n_passwords_to_generate:
        temperature = min(1.3, init_temp+len_generated_set/1000000)      # temperature going smoothly from "init_temp" to 1.3 (+0.1 each 100K pwd)
        starting_characters = get_random_first_char(first_char_frequences)	# first pseudo-random character
        generated_password = get_password(decoder, vocabulary, eos_idx, starting_characters, temperature)
        generated_set.add(generated_password)
        len_generated_set = len(generated_set)
        if n_debugs > 0 and (len_generated_set in idx_debugs or len_generated_set == n_passwords_to_generate-1):
            current_duration = time.time()-start_time; average_duration = current_duration/(len_generated_set)
            time_left = average_duration*(n_passwords_to_generate-len_generated_set); percent = 100*(len_generated_set)/n_passwords_to_generate
            print(f"Duration: "+seconds_to_string(current_duration)+f" ({percent:3.0f}%)  ->  ~"+seconds_to_string(time_left)+f" left")
    print("----------------------------------------------------")
    return generated_set
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################

####################################################################################################################################
############################################################# UTILITIES #########################&###################################
####################################################################################################################################
class TextDataset(mod.torch.utils.data.Dataset):
    def __init__(self, lines, vocabulary, eos_idx):
        self.lines = list(lines)    # convert a "set" object to a list
        self.vocabulary = vocabulary
        self.eos_idx = eos_idx
    def __len__(self):
        return len(self.lines)
    def __getitem__(self, idx):
        return inputTensor(self.lines[idx], self.vocabulary), targetTensor(self.lines[idx], self.vocabulary, self.eos_idx)
##################################################################
##################################################################
def collate_batch(batch):
    batch_inputs, batch_targets = zip(*batch)
    batch_inputs = mod.torch.nn.utils.rnn.pad_sequence(batch_inputs, batch_first=True, padding_value=0)
    batch_targets = mod.torch.nn.utils.rnn.pad_sequence(batch_targets, batch_first=True, padding_value=0)
    return batch_inputs, batch_targets
##################################################################
##################################################################
def get_all_characters(filename, min_occurrences=1):
    vocabulary = []
    with open(filename, "r", encoding="utf-8") as file:
        for line in file:
            char, count = line.split(": ")
            count = int(count)
            if count >= min_occurrences and char not in vocabulary:
                vocabulary.append(char)
    # Category Sorting
    lowercase = sorted([c for c in vocabulary if c in string.ascii_lowercase])
    uppercase = sorted([c for c in vocabulary if c in string.ascii_uppercase])
    digits = sorted([c for c in vocabulary if c in string.digits])
    specials = sorted([c for c in vocabulary if c not in string.ascii_letters + string.digits])
    return "".join(lowercase + uppercase + digits + specials)
##################################################################
##################################################################
def get_first_char_frequences(vocabulary, filename = "data/analysis/first-letter_occurences.txt"):
    frequence_dict = {}
    with open(filename, "r", encoding="utf-8") as file:
        for ligne in file:
            char, occurence = ligne.strip().split(" : ")
            char = char.strip('" ')
            if  char in vocabulary:
                frequence_dict[char] = int(occurence)
    return frequence_dict
##################################################################
##################################################################
def get_random_first_char(frequence_dict):
    char = ""
    while len(char) <= 0:
        char = random.choices(list(frequence_dict.keys()), weights=list(frequence_dict.values()), k=1)[0]
    return char
##################################################################
##################################################################
def seconds_to_string(total_seconds):
    total_seconds = int(total_seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    str_ = f"{hours:02d}h {minutes:02d}m {seconds:02d}s"
    return str_
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################

####################################################################################################################################
################################################################ RUN ###############################################################
####################################################################################################################################
# Train a (new) model
def train_model(train_file = "data/train_mdp.txt", eval_file = "data/eval_mdp.txt", visualize_loss = True):
    if not os.path.exists(par.model_file):
        if not hasattr(mod, par.args.archi):
            raise ValueError(f"The Model \"{par.args.archi}\" isn't defined in my_models.py")
        else:
            # Vocabulary Set-Up
            char_min_occurences = par.parser.get_default("voc_size") - par.args.voc_size + 1
            vocabulary = get_all_characters("data/analysis/character_occurrences.txt", char_min_occurences)
            print(f"All considered characters \"{vocabulary}\"\n")
            n_characters = len(vocabulary) + 1  # len(vocab) + EOS
            eos_idx = n_characters - 1
            # Load Train Data Set-Up
            train_data = readLines(train_file, vocabulary, True)
            train_dataset = TextDataset(train_data, vocabulary, eos_idx)
            # Load Eval Data
            targetted_passwords = readLines(eval_file, vocabulary)
            # Using getattr(mod, archi) to access to several classes (RNNLight/RNN/GRU/LSTM)
            decoder = getattr(mod, par.args.archi)(n_characters, par.args.hidden_size, n_characters, par.args.n_layers).to(mod.device)    
            decoder.train()
            decoder_optimizer = mod.torch.optim.Adam(decoder.parameters(), lr=par.args.lr)
            criterion = mod.torch.nn.CrossEntropyLoss()
            # Randomize train_loader for each epoch
            train_loader = mod.torch.utils.data.DataLoader(train_dataset, batch_size=par.args.batch_size, shuffle=True, drop_last=False, collate_fn=collate_batch)
            losses = []; epochs = []; best_recall = 0.0; best_epoch = -1; best_model = None; patience_counter = 0
            start_time = time.time(); epoch_duration = 0.0; total_time = 0.0
            # 1 epoch -> going through all batches of train_loader (the entire train_dataset)
            if par.args.n_debugs > 0:
                print(f"Training the Model \"{par.model_file.replace('.pt', '')}\"")
            for epoch in range(par.args.max_epochs):
                if par.args.n_debugs > 0:
                    str_ = "#############################################################\n"
                    str_ += f"    Epoch {epoch+1:2d}/{par.args.max_epochs:2d}"
                    total_time += epoch_duration; epoch_start = time.time()
                    epoch_duration = 0.0; idx_debugs = set([int(i*len(train_loader)/par.args.n_debugs) for i in range(1,par.args.n_debugs+1)])
                    if epoch > 0:
                        average_epoch_time = total_time/epoch; time_left = average_epoch_time*(par.args.max_epochs-epoch)
                        str_ += f"  |  "+seconds_to_string(total_time)+f" elapsed ("+seconds_to_string(time_left)+f" left)"
                    print(str_)
                sum_loss = 0
                for i, (batch_inputs, batch_targets) in enumerate(train_loader):
                    loss = propagation(decoder, decoder_optimizer, criterion, batch_inputs, batch_targets)
                    sum_loss += loss
                    if par.args.n_debugs > 0 and (i in idx_debugs or i == len(train_loader)-1):
                        percent = 100*(i+1)/len(train_loader); epoch_duration = time.time()-epoch_start
                        print(f"Epoch duration: "+seconds_to_string(epoch_duration)+f" ({percent:3.0f}%)  ->  Average Loss: {sum_loss/i:5.4f}")
                epochs.append(epoch)
                losses.append(sum_loss / len(train_loader))
                # Evaluation of the Model at the current epoch
                generated_passwords = generate_passwords(decoder, vocabulary, eos_idx, 1.0, 10000)
                matched_passwords = targetted_passwords & generated_passwords
                current_recall = 100 * len(matched_passwords) / len(targetted_passwords)
                # After an "epoch", evaluate if the current model is better than the previous one (considering the "recall" as quality value)
                if current_recall > best_recall:
                    best_recall = current_recall
                    best_epoch = epoch
                    best_model = decoder.state_dict()   # Store model state (Weights)
                    patience_counter = 0
                else:
                    patience_counter += 1
                if par.args.n_debugs > 0:
                    print("#############################################################")
                # Early Stopping
                if patience_counter >= par.args.patience:
                    break
            end_time = time.time()
            # Save Losses and Epochs & Training Time
            json_content = {"training_time": end_time-start_time, 
                            "best_epoch": best_epoch, "best_recall": best_recall, 
                            "losses": losses, "epochs": epochs
                            }
            print(f"Loss saved as \"{par.loss_path}\"")
            with open(par.loss_path, "w") as file:
                json.dump(json_content, file, indent=4)
            # Save (best) Model state (Weights)
            if best_model is not None:
                decoder.load_state_dict(best_model)
            mod.torch.save(decoder, par.model_path)
            print(f"Model saved as \"{par.model_path}\"")
            # Show Loss
            if visualize_loss:
                show_loss(par.loss_path)
            print("\n\n\n")
    else:
        print(f"The Model \"{par.model_path}\" doesn't exist !!!")
##################################################################
##################################################################
# Using a model to generate "n_passwords"
def try_model(model_file = par.model_file, visualize_loss = None):
    if model_file:
        decoder_infos = (model_file.replace(".pt", "")).split("_")
        # Vocabulary Set-Up
        char_min_occurences = par.parser.get_default("voc_size") - int(decoder_infos[0]) + 1
        vocabulary = get_all_characters("data/analysis/character_occurrences.txt", char_min_occurences)
        print(f"All considered characters \"{vocabulary}\"")
        n_characters = len(vocabulary) + 1  # len(vocab) + EOS
        eos_idx = n_characters - 1
        #all_patterns = get_all_patterns("data/analysis/pattern_occurrences.txt", 1) # peut etre utile avec la fonction "get_password_score"
        # Using getattr(mod, archi) to access to several classes (RNNLight/RNN/GRU/LSTM)
        decoder = getattr(mod, decoder_infos[1])(n_characters, int(decoder_infos[2]), n_characters, int(decoder_infos[3])).to(mod.device)
        print(f"Try from \"{model_file}\"")
        decoder = mod.torch.load(par.models_folder+"/"+model_file, weights_only=False, map_location=mod.torch.device(mod.device))
        decoder.eval()
        # For GPU use (flatten Weights)
        for module in decoder.modules():
            if isinstance(module, (mod.torch.nn.RNNBase, mod.torch.nn.RNN, mod.torch.nn.GRU, mod.torch.nn.LSTM)):
                module.flatten_parameters()
        # Get the first characater frequences
        first_char_frequences = get_first_char_frequences(vocabulary)
        print("------------------------------------------------------------------------")
        print(f"Generating {par.args.n_pwd} password(s) ...")
        # Generate n results
        for _ in range(par.args.n_pwd):
            starting_characters = get_random_first_char(first_char_frequences) # first pseudo-random character
            generated_password = get_password(decoder, vocabulary, eos_idx, starting_characters, par.args.temp)
            print(generated_password)
        print("------------------------------------------------------------------------")
        print("\n")
        if visualize_loss:
            show_loss(par.losses_folder + "/" + model_file.replace(".pt",".json"))
    else:
        print(f"Wrong \"model_file\" that is currently \"{model_file}\" !")
##################################################################
##################################################################
# Trying all models using the try_model method
def try_all_models(visualize_loss = True):
    if os.listdir(par.models_folder):
        for model_file in os.listdir(par.models_folder):
            try_model(model_file, visualize_loss)
    else:
        print(f"The folder \"{par.models_folder}\" doesn't exist in the Project repository !")
##################################################################
##################################################################
# Give a score to a Model by comparing the generated passwords to the ones stored in a predifined file
def test_model(test_file = "data/test_mdp.txt", model_file = par.model_file, show_found_passwords = True, save_folder = None):
    if os.path.exists(test_file):
        if model_file:
            decoder_infos = (model_file.replace(".pt", "")).split("_")
            # Vocabulary Set-Up
            char_min_occurences = par.parser.get_default("voc_size") - int(decoder_infos[0]) + 1
            vocabulary = get_all_characters("data/analysis/character_occurrences.txt", char_min_occurences)
            print(f"All considered characters \"{vocabulary}\"")
            n_characters = len(vocabulary) + 1  # len(vocab) + EOS
            eos_idx = n_characters - 1
            # Using getattr(mod, archi) to access to several classes (RNNLight/RNN/GRU/LSTM)
            decoder = getattr(mod, decoder_infos[1])(n_characters, int(decoder_infos[2]), n_characters, int(decoder_infos[3])).to(mod.device)
            decoder = mod.torch.load(par.models_folder+"/"+model_file, weights_only=False, map_location=mod.torch.device(mod.device))
            decoder.eval()
            # For GPU use (flatten Weights)
            for module in decoder.modules():
                if isinstance(module, (mod.torch.nn.RNNBase, mod.torch.nn.RNN, mod.torch.nn.GRU, mod.torch.nn.LSTM)):
                    module.flatten_parameters()
            # Generate "n_pwd" and see which ones are matched to the "test_file.txt"
            print(f"Generating \"{par.args.n_pwd}\" passwords and compare them with those in \"{test_file}\"")
            generated_passwords = generate_passwords(decoder, vocabulary, eos_idx, par.args.temp, par.args.n_pwd, par.args.n_debugs)
            targetted_passwords = readLines(test_file, vocabulary)
            matched_passwords = generated_passwords & targetted_passwords
            accuracy = 100 * len(matched_passwords) / par.args.n_pwd            # ratio between the number of passwords found and the total number of words it generated
            recall = 100 * len(matched_passwords) / len(targetted_passwords)    # ratio between the number of passwords found and the total number of passwords to be found
            print(f"The Model \"{model_file}\" found {len(matched_passwords)} correct passwords")
            print(f"The Model has an accuracy of {accuracy:0.3f}% and a recall of {recall:0.3f}%")
            # Show the found passwords if needed
            if show_found_passwords:
                print("------------------------------------------------------------------------")
                print(f"The several PASSWORDS that have been found are ...")
                # Generate n results
                for password in matched_passwords:
                    print(password)
                print("------------------------------------------------------------------------\n")
            print("\n\n")
            # Save the results in the "save_folder" if needed
            if save_folder is not None:
                result = {
                    "model_name": model_file.replace(".pt", ""),
                    "n_generated": par.args.n_pwd,
                    "n_matches": len(matched_passwords),
                    "test_size": len(targetted_passwords),
                    "accuracy": accuracy,
                    "recall": recall
                }
                with open(save_folder+model_file.replace(".pt", "")+"_"+"test-"+str(par.args.n_pwd)+"pwd-"+str(par.args.temp)+"temp.json", "w") as f:
                    json.dump(result, f, indent=4)
            # Save the generated passwords if needed
            if par.args.save_test:
                with open(f"{save_folder}{model_file.replace('.pt', '')}_gen-{par.args.n_pwd}.txt", "w", encoding="utf-8") as file:
                    for password in generated_passwords:
                        file.write(password+"\n")
        else:
            print(f"Wrong \"model_file\" that is currently \"{model_file}\" !")
    else:
        print(f"Missing \"test_file.txt\" that is currently \"{test_file}\" !")
##################################################################
##################################################################
# testuating all Models using the test_model method
def test_all_models(test_file = "data/test_mdp.txt", show_found_passwords = False, save_folder = None):
    if os.listdir(par.models_folder):
        for model_file in os.listdir(par.models_folder):
            test_model(test_file, model_file, show_found_passwords, save_folder)
    else:
        print(f"The folder \"{par.models_folder}\" doesn't exist in the Project repository !")
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################