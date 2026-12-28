# benchmark -w 100-25k --pareto --resummarize
# benchmark -w 100-25k --pareto --all-null --resummarize
# benchmark -w 5k 10k 15k 20k --pareto em
# benchmark -w 5k 10k 15k 20k --pareto transition
# benchmark -w 5k 10k 15k 20k --pareto hmm
# benchmark -w 5k 10k 15k 20k --bootstrap 0.05

# phlag 10X/down/N228/37-62 10X/up/N228/37-62 recombination/up/N228/37-62 recombination/down/N228/37-62 --pareto
# phlag 10X/up/N709/42-57 recombination/down/N499/47-52 --pareto --all-null
# phlag admixture/high/Cariamiformes_Falconiformes_rate090-time6099554/45-55 --pareto 
# phlag admixture/low/N340_Eubuccobourcierii_rate090-time1599554/45-55 --pareto 
# phlag admixture/high/Columbiformes_Mesitornisunicolor_rate090-time6066340 --pareto 
# phlag admixture/low/N491_N482_rate090-time2599554 --pareto 
# phlag 10X/down/N343/37-62 10X/down/N473/49-51 --pareto 
# phlag 10X/down/N363/49-51 10X/down/N363/47-52 10X/down/N363/45-55 10X/down/N363/42-57 --pareto 
# phlag recombination/down/N550/45-55 recombination/up/N690/45-55 10X/up/N709/45-55 recombination/down/N499/45-55 --pareto 
# phlag admixture/low/N482_N477_rate090-time2599554/37-62 recombination/up/N690/45-55 recombination/down/N499/45-55 10X/up/N679/49-51 --pareto 
# phlag recombination/down/N499/47-52 10X/up/N709/42-57 --pareto -b --all-null
# benchmark --pareto --ehd
# benchmark --pareto oracle
# benchmark --joint --lam 1 --no-jitter
# benchmark --joint --lam 1e-3 1e-2 0.1 1 --lm-best

# benchmark --joint --lam 0.02 0.04 0.06 0.08 # --annealing
# benchmark --joint --lam 1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1 --entropy-scale
# benchmark --joint --lam 1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1 --bd-ll
# benchmark --joint --lam 1e-4 1e-3 1e-2 1e-1 1 --no-prior
# benchmark --joint --lam 0.4 0.7 -b --entropy-scale
# benchmark --pareto --joint

# benchmark --topologies AABB
# benchmark --topologies ABBA BABA

# benchmark -L 1
# benchmark --kde hmm
# benchmark --kde -Lk 0 -l 0 1
# benchmark --kde likelihood
benchmark --kde-loo -Lk 0 -lk 1 -l 
# benchmark --kde-loo likelihood
# benchmark --pareto knee

# benchmark --rho 0.7
# benchmark --pareto
benchmark --pareto likelihood