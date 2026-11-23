# benchmark -w 100-25k --pareto --resummarize
# benchmark -w 100-25k --pareto --all-null --resummarize
# benchmark -w 5k 10k 15k 20k --pareto em
# benchmark -w 5k 10k 15k 20k --pareto transition
# benchmark -w 5k 10k 15k 20k --pareto hmm
# benchmark -w 5k 10k 15k 20k --bootstrap 0.05

# benchmark -w 5k 10k 15k 20k --null-chunks n8n11n9n2n4n7n1n12n10n5n6n3
# benchmark -w 5k 10k 15k 20k --null-chunks n2n10n8n9n11n6n7n4n3n12n1n5
# benchmark -w 10k --ap repulsion --lam 1e-4 1e-3 1e-2 0.1 1 5 --eig-floor --rho 0.9 --beta 4 # -b --annealing
# benchmark -w 10k --pareto --ehd

# benchmark -w 10k --ap repulsion --lam 1e-4 1e-3 1e-2 0.1 0.5 1 5 --rho 0.9 --beta 4 

phlag 10X/up/N709/42-57 recombination/down/N499/47-52 --pareto --all-null --ehd
phlag admixture/high/Cariamiformes_Falconiformes_rate090-time6099554/45-55 --pareto --ehd
phlag admixture/low/N340_Eubuccobourcierii_rate090-time1599554/45-55 --pareto --ehd
phlag admixture/high/Columbiformes_Mesitornisunicolor_rate090-time6066340 --pareto --ehd
phlag admixture/low/N491_N482_rate090-time2599554 --pareto --ehd
phlag 10X/down/N343/37-62 10X/down/N473/49-51 --pareto --ehd
phlag 10X/down/N363/49-51 10X/down/N363/47-52 10X/down/N363/45-55 10X/down/N363/42-57 --pareto --ehd
phlag recombination/down/N550/45-55 recombination/up/N690/45-55 10X/up/N709/45-55 recombination/down/N499/45-55 --pareto --ehd
# benchmark -w 10k --pareto --ehd

# benchmark -w 10k --pareto oracle --ehd