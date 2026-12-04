# SpOC 2 – Quantum Communications Constellations

Projekt për lëndën *Dizajni dhe Analiza e Algoritmeve*. Objektivi: të gjendet një përafrim sa më i mirë i
frontit Pareto për sfidën e ESA-s *SpOC 2: Quantum Communications Constellations* (2 objektiva, 20 variabla,
deri në 100 zgjidhje; rezultati = −hipervolum × 10000 me pikë referente [1.2, 1.4], sa më negativ aq më mirë).

## Struktura
```
src/solver.py                 zgjidhësi (evaluator i shpejtë + algoritmet)
src/udp.py                    UDP zyrtare e ESA-s (pykep zëvendësuar me shim)
data/spoc2/constellations/rovers.txt   100 pozicionet e kandidatëve për rover
notebooks/spoc2_kaggle_selfcontained.ipynb   notebook i gatshëm për Kaggle
REPORT.md                     raporti i projektit
docs/ALGORITHMS_AND_FORMULAS.md   formulat e problemit, pseudokodi, kompleksiteti dhe arsyetimi i algoritmeve
solution/submission_BEST_-6447.27.json   ZGJIDHJA MË E MIRË (100 vektorë, score −6447.272375, GA 600 min + dy iterime feta f2 + rafinim)
results/                      logjet e ekzekutimeve (300 min, A 600 min, B 600 min) dhe timeline e score-it të A
notebooks/A_*, B_*, C_*       notebook-ë për ekzekutim të gjatë (seed 1/2) dhe bashkim
baselines/baseline_pymoo_nsga2.ipynb      baza NSGA-II me pymoo (−5986.8, 1920 vlerësime)
notebooks/D_benchmark_algorithms.ipynb   krahasimi i 6 algoritmeve me të njëjtën kohë dhe seed
```

## Zgjidhja më e mirë
`solution/submission_BEST_-6447.27.json`: 100 vektorë me 20 numra secili (formati i kërkuar nga ESA). Score −6447.272375 sipas evaluatorit tonë të shpejtë, që përputhet me UDP-në
(diferenca relative 6e-16). Nuk është dorëzuar në portal. Ekzekutimi që e prodhoi: `python src/solver.py --udp src/udp.py --minutes 600 --algo ga --seed 1` (faza 1), pastaj `python src/solver.py --udp src/udp.py --minutes 300 --slice 0.9 --polish 0.1 --seed-file <dalja e fazës 1> --seed 5` (faza 2, notebook L)
(rezultati ndryshon pak nga ekzekutimi në ekzekutim, sepse cikli është i bazuar në kohë).
Për ta kontrolluar vetë me UDP-në origjinale: ngarko vektorët dhe thirr `fitness()` te `src/udp.py` (kërkon `pykep` ose `sgp4`).

## Ekzekutimi lokal
```
pip install -r requirements.txt
cd <rrënja e projektit>          # UDP lexon ./data/spoc2/constellations/rovers.txt
python src/solver.py --udp src/udp.py --verify 3                      # evaluatori i shpejtë = origjinali
python src/solver.py --udp src/udp.py --oracle-check                  # kontrolli i orakullit të rover-ave
python src/solver.py --udp src/udp.py --minutes 300 --polish 0.9 --seed 1 --out results/submission1.json
python src/solver.py --udp src/udp.py --merge results/submission1.json results/submission2.json --out results/merged.json
python src/solver.py --udp src/udp.py --minutes 120 --init 0 --polish 1.0 --seed-file results/merged.json --out results/final.json
```
Opsioni `--algo` (random | ga | de | nsga2 | smsemoa | memetic) ekzekuton secilin algoritëm veçmas për krahasim.

## Ekzekutimi në Kaggle
Ngarko `notebooks/spoc2_kaggle_selfcontained.ipynb` (File → Import Notebook), vendos Internet = On,
Accelerator = None. Për ekzekutim të gjatë përdor Save Version → Save & Run All (Commit); rezultati del te Output.
Shënim: sesionet interaktive boshatisin `/kaggle/working` kur riniset, prandaj shkarko çdo `.json` të rëndësishëm.

## Dërgimi
Ngarko `submission*.json` te optimise.esa.int (nuk u testua: portali nuk po lidhej) (maks. 100 vektorë). Formatin e JSON-it krahasoje me shembullin
e platformës përpara se ta dërgosh.

## Rezultati
Score më i mirë i matur me skedar në dorë: **−6447.272375** (100 zgjidhje; GA 600 min, pastaj dy iterime feta f2 + rafinim, 300 min secili; timeline te `results/scores_timeline_merge_N2_N3.log`). GA vetëm dha −6426.56. Memetic me 600 min dha −6425.081875 (`results/run_log_600min_A_seed1_polish04.txt`). Ekzekutimet 300-minutëshe dhanë −6400.64 dhe −6404.22; ekzekutimi 1 dha −6400.640209. Detaje, kufizime dhe çka mbetet e hapur: shih `REPORT.md`.

## Licenca dhe burimet
`src/udp.py` bazohet në UDP-në e ESA-s për SpOC 2. Kontrollo licencën e burimit origjinal para se ta publikosh publikisht.
Zgjidh vetë licencën për kodin tënd (`solver.py`); nuk e kam zgjedhur unë.
