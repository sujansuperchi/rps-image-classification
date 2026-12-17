# grafico riassuntivo per il report: test originale, foto nuove e mano sul verde
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MET_DIR = '../results/metrics'

foto = pd.read_csv(MET_DIR + '/newphotos_results.csv').set_index('model')
verde = pd.read_csv(MET_DIR + '/newphotos_on_green.csv')
verde = verde[verde['input'] == 'on green'].set_index('model')
swap = pd.read_csv(MET_DIR + '/background_swap_results.csv')
test = swap[swap['background'] == 'original'].set_index('model')
mob = pd.read_csv(MET_DIR + '/mobilenet_robustness.csv')
mob = mob[mob['model'] == 'MobileNetV2'].set_index('set')

modelli = ['SVM gray', 'SVM no-bg', 'CNN no-aug', 'CNN aug']
nomi = ['SVM', 'SVM, background\nremoved', 'Small CNN', 'Small CNN with\naugmentation', 'MobileNetV2']

gruppi = [('Test set', test, 'original test', '#4c72b0'),
          ('My photos', foto, 'new photos (all)', '#c44e52'),
          ('My hand on green', verde, 'hand on green', '#55a868')]

x = np.arange(len(nomi))
plt.figure(figsize=(9, 3.4))
for j, (nome, tab, riga_mob, colore) in enumerate(gruppi):
    acc = list(tab.loc[modelli, 'accuracy']) + [mob.loc[riga_mob, 'accuracy']]
    std = list(tab.loc[modelli, 'accuracy_std'].fillna(0)) + [mob.loc[riga_mob, 'accuracy_std']]
    pos = x + (j - 1) * 0.27
    plt.bar(pos, acc, 0.27, label=nome, color=colore)
    plt.errorbar(pos[2:], acc[2:], yerr=std[2:], fmt='none', color='black', capsize=3, linewidth=1)
    for k in range(len(acc)):
        plt.text(pos[k], acc[k] + std[k] + 0.015, f'{acc[k]:.2f}', ha='center', fontsize=8)
plt.axhline(1 / 3, color='gray', linestyle='--', linewidth=1, label='Random guess')
plt.xticks(x, nomi)
plt.ylabel('Accuracy')
plt.ylim(0, 1.28)
plt.yticks(np.arange(0, 1.01, 0.2))
plt.legend(loc='upper center', ncol=4, frameon=False)
plt.gca().spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('../results/figures/report_accuracy.png', dpi=200)
