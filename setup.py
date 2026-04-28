import re
import random
import os
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

####################################################################################################################################
####################################################################################################################################
####################################################################################################################################
def gaussian_curve(mean, std_dev, lengths_x, lengths_y, show = True):
    """
    Ajoute une courbe de Gauss sur un histogramme existant.

    Paramètres :
    - mean : float, moyenne des longueurs de mots
    - std_dev : float, écart-type des longueurs de mots
    - lengths_x : list, valeurs uniques des longueurs de mots
    - lengths_y : list, fréquences des longueurs de mots
    """
    x = np.linspace(min(lengths_x), max(lengths_x), 100)  # Générer des valeurs pour la courbe
    gauss_curve = (1 / (std_dev * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std_dev) ** 2)
    gauss_curve *= max(lengths_y) / max(gauss_curve)  # Mise à l'échelle pour correspondre à l'histogramme
    if show:
        plt.plot(x, gauss_curve, color="darkblue", linestyle="dashed", linewidth=2, label="Courbe de Gauss")
        plt.legend()
    return gauss_curve
##################################################################
##################################################################
# Merge a list of file into one output file
def merge_files(files_to_merge = ["data/initial_data/eval.txt", "data/initial_data/train.txt"], output_filename = "data/all_mdp.txt"):
    os.makedirs("data/analysis", exist_ok=True)
    with open(output_filename, "w", encoding="utf-8") as output_file:
        for file in files_to_merge:
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    output_file.write(line)
    print("Merge completed !\n")
##################################################################
##################################################################
# From a file, create a Train & Eval & Test files
def create_train_eval_test_files(filename = "data/all_mdp.txt", train_ratio = 0.7, eval_ratio = 0.15):
    if train_ratio + eval_ratio < 1:
        with open(filename, "r", encoding="utf-8") as file:
            lines = file.readlines()
        random.shuffle(lines); train_size = int(train_ratio*len(lines)); eval_size = int(eval_ratio*len(lines))
        train_data = lines[:train_size]; eval_data = lines[train_size:train_size+eval_size]; test_data = lines[train_size+eval_size:]
        with open("data/train_mdp.txt", "w", encoding="utf-8") as train_file:
            train_file.writelines(train_data)
        with open("data/eval_mdp.txt", "w", encoding="utf-8") as eval_file:
            eval_file.writelines(eval_data)
        with open("data/test_mdp.txt", "w", encoding="utf-8") as test_file:
            test_file.writelines(test_data)
        print("Train & Eval & Test files created !")
    else:
        print(f"Modify your files ratio to make the sum below 1 !")
##################################################################
##################################################################
# Get Infos about the Initial Corpus
def data_info(filename = "data/all_mdp.txt", show = True, save = True):
    words = []; letter_counts = Counter()
    with open(filename, "r", encoding="utf-8") as file:
        for line in file:
            if line:
                words.extend(re.findall(r"\w+", line))
                first_letter = line[0]
                letter_counts[first_letter] += 1
    all_words = len(words)
    lengths = [len(word) for word in words]; word_length = np.mean(lengths) if lengths else 0
    variance = np.var(lengths) if lengths else 0
    standard_deviation = np.sqrt(variance)  # écart-type
    print(f"Corpus size : {str(all_words)}")
    print(f"Average word length : {word_length:.2f}")
    print(f"Standard deviation of word lengths : {standard_deviation:.2f}")
    letters = 0; digits = 0; specials = 0
    letters_digits = 0; special_letters = 0; special_digits = 0
    letters_special_digits = 0
    for word in words:
        has_character = any(c.isalpha() for c in word)
        has_digit = any(c.isdigit() for c in word)
        has_special = any(not c.isalnum() for c in word)
        if has_character and not has_digit and not has_special:
            letters += 1
        elif has_digit and not has_character and not has_special:
            digits += 1
        elif has_special and not has_character and not has_digit:
            specials += 1
        elif has_character and has_digit and not has_special:
            letters_digits += 1
        elif has_character and has_special and not has_digit:
            special_letters += 1
        elif has_digit and has_special and not has_character:
            special_digits += 1
        elif has_character and has_digit and has_special:
            letters_special_digits += 1
    # Compute percentages
    categories = ["Letters", "Digits", "Special Characters", "Letters & Digits", "Letters & Special Characters", 
                  "Digits & Special Characters", "Letters & Digits & Special Characters"]
    occurences = [letters, digits, specials, letters_digits, special_letters, special_digits, letters_special_digits]
    percentages = [np.round((v / all_words) * 100, 4) for v in occurences]
    for i, category in enumerate(categories):
        print(f"{occurences[i]} ({percentages[i]}%) word(s) contain(s) \"{category}\"")
    word_counter = Counter(words)
    redondants = {word: count for word, count in word_counter.items() if count > 1}
    print(f"\n{len(redondants)} that appear more than once\n")
    # Save data_info
    if save:
        # Occurences of certain patterns (minimum of 2 char)
        with open("data/analysis/pattern_occurrences.txt", "w", encoding="utf-8") as output_file1:
            for word, word_count in word_counter.most_common():
                if len(word) >= 2:
                    output_file1.write(f"\"{word}\" : {word_count}\n")
        # First Letters occurences
        with open("data/analysis/first-letter_occurences.txt", "w", encoding="utf-8") as output_file2:
            for letter, letter_count in letter_counts.most_common():
                output_file2.write(f"\"{letter}\" : {letter_count}\n")
    # Graph
    plt.figure(figsize=(12, 6))
    bars = plt.bar(categories, percentages, color=["blue", "orange", "red", "purple", "green", "brown", "black"])
    plt.xlabel("Type de mots", fontsize=12)
    plt.ylabel("Pourcentage de mots (%)", fontsize=12)
    plt.title("Distribution des types de mots", fontsize=14)
    plt.xticks(rotation=45)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    for bar, pourcentage in zip(bars, percentages):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{pourcentage:.2f}%", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig("data/analysis/distribution_word_types.png")
    plt.show()
    lengths_counter = Counter(lengths)
    lengths_x, lengths_y = zip(*[(l, c) for l, c in sorted(lengths_counter.items()) if c > 5 and l <= 20]) # Filter extreme values
    plt.figure(figsize=(12, 6))
    plt.bar(lengths_x, lengths_y, color="lightcoral")
    plt.xlabel("Taille du mot (caractères)", fontsize=12)
    plt.ylabel("Nombre de mots", fontsize=12)
    plt.title("Distribution des tailles des mots dans le corpus", fontsize=14)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(lengths_x, rotation=45)
    plt.tight_layout()
    gaussian_curve(word_length, standard_deviation, lengths_x, lengths_y, True)
    plt.savefig("data/analysis/distribution_password_lengths.png")
    plt.show()
    pattern_occurences = []
    for word, word_count in word_counter.most_common():
        pattern_occurences.append(word_count)
    median_val = np.median(pattern_occurences)
    plt.hist(pattern_occurences, bins=100, color="blue", edgecolor="black", log=True)
    plt.xscale("log")
    plt.axvline(median_val, color="red", linewidth=2, label=f"Médiane: {median_val:.2f}")
    plt.legend()
    plt.xlabel("Nombre d'occurrences d'un pattern")
    plt.ylabel("Nombre de patterns")
    plt.title("Distribution du nombre d'occurrences des patterns")
    plt.savefig("data/analysis/distribution_pattern_lengths.png")
    plt.show()
##################################################################
##################################################################
# Show the number of Occurences of each word from the filename (output savable)
def show_occurences(filename = "data/all_mdp.txt", output_filename = "data/analysis/character_occurrences.txt", top_n = 30, show = True, save = True):
    counter = Counter(); char_labels = []; char_occurences = []
    with open(filename, "r", encoding="utf-8") as file1:
        for line in file1:
            counter.update(line)
    with open(output_filename, "w", encoding="utf-8") as output_file:
        for char, count in counter.most_common():
            if char != "\n":
                output_file.write(f"{char}: {count}\n")
                char_labels.append(char); char_occurences.append(count)
    plt.figure(figsize=(12, 6))
    plt.bar(char_labels[:top_n], char_occurences[:top_n], color="skyblue")
    plt.xlabel("Caractères")
    plt.ylabel("Occurrences")
    plt.title(f"Top-{top_n} des caractères les plus fréquents")
    plt.xticks(rotation=45)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    if save:
        plt.savefig(f"data/analysis/top-{top_n}_character_occurrences.png")
    if show:
        plt.show()
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################



if __name__ == "__main__":
    # Merge 2 files (initial data were one Train & Eval file)
    #merge_files()
    # Info & Graphs about corpus
    #data_info()
    show_occurences(top_n=10)
    # Split intial corpus into 2 seperated files (Train & Eval file)
    #create_train_eval_test_files()
    
