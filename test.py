def fusionner_mots_uniques(fichier1, fichier2, fichier3, fichier_sortie):
    mots_uniques = set()
    for fichier in [fichier1, fichier2, fichier3]:
        with open(fichier, 'r', encoding='utf-8') as f:
            for ligne in f:
                mot = ligne.strip()
                if mot:
                    mots_uniques.add(mot)
    with open(fichier_sortie, 'w', encoding='utf-8') as f_out:
        for mot in sorted(mots_uniques):
            f_out.write(mot + '\n')

result_folder = "results/"
fusionner_mots_uniques(result_folder+"fichier1.txt", result_folder+"fichier2.txt", result_folder+"fichier3.txt", result_folder+"gen_pwd.txt")
