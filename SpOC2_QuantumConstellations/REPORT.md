# Raport: Optimizimi i konstelacioneve kuantike komunikuese (ESA SpOC 2)

## 1. Problemi
Dy konstelacione Walker (parametrat orbitalë a, e, i, ω, η dhe S, P, F secili) dhe 4 rover të zgjedhur nga 100 kandidatë.
Dy objektiva për minimizim: (f1) kosto mesatare e shtegut më të shkurtër mothership→rover mbi 10 epoka, normalizuar me 34;
(f2) kosto e infrastrukturës η₁S₁P₁ + η₂S₂P₂ (normalizuar me 10⁵). Kufizime: distanca ndërmjet rover-ave ≥ 3000 km,
distanca ndërmjet çdo dy nyjeve ≥ 50 km. Vlerësimi: hipervolum i frontit (maks. 100 zgjidhje) me pikë referente [1.2, 1.4].
Variablat: 10 reale + 10 të plota (S, P, F për të dy konstelacionet dhe indekset e 4 rover-ave).

## 2. Metoda
1. **Evaluator i shpejtë.** Funksioni origjinal ndërton grafin me cikle Python dhe networkx. E rishkrova me numpy dhe
   `scipy.sparse.csgraph.dijkstra`. Provuar mbi UDP-në e vërtetë: diferenca relative ≈ 6·10⁻¹⁶, vlerësimi 30–90 herë më i shpejtë
   (≈0.02 s për zgjidhje kundrejt 0.5–4 s).
2. **Faza 1 – lejueshmëria.** Nëse inicializimi nuk jep zgjidhje të lejueshme, mutacion mbi elitën që minimizon shkeljen e kufizimeve.
3. **Faza 2 – SMS-EMOA.** Front me ≤100 pika; pika me kontributin më të vogël në hipervolum hiqet (formulë e saktë 2D).
   Fëmijët krijohen me mutacion (Gaussian, log-normal për η, hapa ±k për numrat e plotë) dhe me rikombinim DE/rand/1/bin.
4. **Faza 3 – kërkim lokal (memetik):**
   - *Kërkim i plotë i numrave të plotë:* për çdo pikë provohet çdo vlerë e çdo variable të plotë (~450 vlerësime/pikë);
   - *Transplantim blloqesh:* rover-at ose një konstelacion i plotë kopjohet nga një pikë te tjetra;
   - *Lëvizje (S,P,F):* ndërrim i përbashkët me rishkallëzim të η-s që kostoja η·S·P të mbetet e njëjtë;
   - *Orakulli i rover-ave:* llogaritet kostoja e shtegut për të 100 rover-at njëherësh dhe zgjidhet kombinimi më i mirë i 4-ve
     që respekton distancën ≥ 3000 km (parashikimi përputhet me f1 të vërtetë me saktësi ≈10⁻¹⁵);
   - *CMA-ES* (i shkruar brenda skedarit) mbi parametrat realë, me objektiv përmirësimin e hipervolumit kur zëvendësohet pika.
5. **Bashkim frontesh** (`--merge`) nga ekzekutime me seed të ndryshëm.

## 3. Rezultate të matura (Kaggle, 4 bërthama CPU)
| Ekzekutimi | Buxheti | Score (−HV·10⁴) |
|---|---|---|
| Fillimi: 3001 pika të rastësishme | 3001 vlerësime | −5645.4 |
| pymoo NSGA-II (`baselines/baseline_pymoo_nsga2.ipynb`), 81 zgjidhje | 64×30 = 1920 vlerësime, UDP origjinale | −5986.8 |
| SMS-EMOA, solveri i vjetër | 10 min | −6298 … −6304 |
| Solveri i vjetër me rafinim | 20 min | −6328.9 |
| Solveri i vjetër | ≈60 min | −6358.7 |
| Solveri final, provë me të njëjtat parametra (3 ekzekutime) | 5 min, polish 0.9 | −6146.4, −6149.8, −6204.9 |
| Solveri final, 300 min, seed 1, polish 0.5 (ekzekutimi 1) | 300 min | −6400.64 |
| Solveri final, 300 min, seed 1, polish 0.5 (ekzekutimi 2) | 300 min | −6404.22 |
| Solveri final, 600 min, memetic, seed 1, polish 0.4 (notebook A) | 600 min | −6425.08 |
| Solveri final, 600 min, GA, seed 1 (notebook F, pa rafinim) | 600 min | −6426.56 |
| Nisur nga zgjidhja GA: feta f2 + rafinim (notebook L) | +300 min | −6437.17 |
| Nisur nga L, i njëjti proces (notebook M, seed 7) | +300 min | −6440.26 |
| Nisur nga M, 3 ekzekutime paralele (N2, N3) | +300 min | −6447.14 (N2) |
| Bashkim N2+N3 (`--merge`), verifikuar me UDP zyrtare: 0/100 shkelje | | **−6447.27** (zgjidhja përfundimtare) |
| Solveri final, 600 min, seed 2, polish 0.6 (notebook B) | 600 min | −6403.06 |

Gjetjet kryesore nga matjet:
- **Variancë.** Të njëjtat parametra dhe seed dhanë −6400.64 dhe −6404.22 (3.6 pikë dallim), sepse cikli është i bazuar në kohë dhe punon paralelisht.
  Provat 5-minutëshe me parametra identikë ranë nga −6146 deri −6205 (58 pikë). Një ekzekutim i vetëm nuk provon se një algoritëm është më i mirë.
- **Eksplorimi është kryesisht i riprodhueshëm.** Të dy ekzekutimet 300-minutëshe kanë të njëjtën trajektore: plafon rreth −6354 në gjeneratën ≈9000
  dhe kërcim rreth gjeneratës ≈26000. Fazat ndryshojnë në rafinim.
- **Orakulli i rover-ave.** Në një prej provave 5-minutëshe shtoi ≈53 pikë (−6149.8 → −6202.7); në të tjerat shtoi ≈0. Është i fuqishëm por i paqëndrueshëm; matur vetëm në prova 5-minutëshe.
- **Më shumë kohë eksplorimi ndihmoi shumë (e matur).** Ekzekutimi A (600 min, polish 0.4, pra 360 min eksplorim) arriti −6425.08.
  Në gjeneratën ≈36400 kishte −6398.4, pothuajse identik me ekzekutimin 300-minutësh, por ai ekzekutim ndaloi eksplorimin aty,
  ndërsa A vazhdoi me kërcime (−6403 në gjeneratën 45184, −6413 në 57000, −6420 në 64000) deri në −6423.6 në gjeneratën 77656. Pra parashikimi im
  se 600 minuta japin vetëm disa pikë më shumë ishte gabim: dhanë rreth 21 pikë. Eksplorimi ishte ende në rritje kur mbaroi.
- **Notebook B (seed 2, polish 0.6, 240 min eksplorim) dha −6403.06.** Eksplorimi mbaroi te −6399.45 (gjenerata 50228); rafinimi shtoi 3.6 pikë, por pothuajse gjithçka brenda 20 minutave të para; pas kësaj mbeti i sheshtë (−6403.06) për rreth 5 orë.
  Seed-i 2 ngeci gjatë në plafone (p.sh. rreth −6395.5 nga gjenerata 20000 deri 28000), kurse seed-i 1 kishte kërcime më herët. Pra seed-i ka ndikim të madh, dhe me një seed për secilin variant nuk mund të veçojmë efektin e `--polish` nga efekti i seed-it.
- **GA me 600 minuta (notebook F) dha −6426.56, memetic (A) dha −6425.08.** Me të njëjtin buxhet, GA pa rafinim del 1.5 pikë më mirë, por kjo është brenda variancës së matur
  (dy ekzekutime 300-minutëshe me të njëjtat parametra dallonin 3.6 pikë) dhe kemi vetëm një seed për secilin. Pra përfundimi i ndershëm është: **GA dhe memetic janë të pandashëm në këtë buxhet**.
  GA bëri 132 563 gjenerata dhe po përmirësohej ende ngadalë në fund (−6424.03 në gjeneratën 99 963, −6426.57 në 132 563). Rafinimi nuk është arsyeja e rezultatit të mirë të A; eksplorimi i gjatë është.
- **Faza me pesha (notebook K, algoritmi E) nuk dha asnjë përmirësim.** Nisur nga zgjidhja GA (−6426.5603), 23 rrotullime të plota mbi 40 pesha secili lanë score-in të pandryshuar në të gjitha shifrat e shfaqura (−6426.5603).
  Pra ideja jonë e CMA-ES me objektiv të vetëm, me numrat e plotë fiksë, nuk gjen asgjë mbi këtë front. Nuk e kemi diagnostikuar arsyen (kandidatët mund të jenë të papranueshëm ose të dominuar nga fronti ekzistues); është rezultat negativ i matur, jo i shpjeguar.
- **Faza me feta f2 (notebook L), pastaj rafinim: −6437.17 (më i miri i matur).** Nisur nga zgjidhja GA (−6426.56), 24 feta f2 (DE global për secilin nivel, rreth 11 min secila, rreth 270 min gjithsej)
  dhe pastaj 30 min rafinim (`--slice 0.9 --polish 0.1`). Rrjedha: në tre fetat e para score-i nuk lëvizi (gabimisht e kishim konsideruar të pafrytshme pas 35 minutash), pastaj −6426.64, −6427.27, −6428.74, −6429.67 (+3.1 gjithsej nga fetat);
  rafinimi shtoi **+7.5 pikë** (−6429.67 në −6437.17), pothuajse të gjitha në 8 minutat e para (−6436.69), pastaj ngeci. Pra efekti kryesor del nga kombinimi: fetat krijojnë pika të ndryshme dhe rafinimi i shfrytëzon.
  Nuk e dimë nëse fetat vetëm, rafinimi vetëm nga GA, apo kombinimi është arsyeja; nuk kemi ekzekutim kontrolli (GA, pastaj vetëm rafinim 30 min).
- **Iterimi i dytë (notebook M) nga zgjidhja L: −6440.26 (+3.1 mbi −6437.17).** Fillimi në M ishte −6436.62 me 99 pika, jo −6437.17 me 100: kur zgjidhja e L u rivlerësua në ekzekutimin e ri, **një pikë u refuzua si e papranueshme** (ndoshta kufizim kufitar; nuk e kemi diagnostikuar).
  Feta f2 e çuan në −6439.90 (kërcim +2.4 rreth orës 4 të fazës, pastaj përmirësime të vogla), rafinimi shtoi +0.36. Pra fitimet po zvogëlohen: GA→L +10.6, L→M +3.1 (ose +3.6 nga fillimi i M).
  Kjo sugjeron të verifikohet kufizimi i çdo zgjidhjeje të përfundimtare me UDP-në origjinale para dorëzimit.
- **Iterimi i tretë: N2 −6447.14, N3 −6442.83 (nisur nga −6440.26, 300 min, seed 12/13).** Të dy janë përmirësime të mëdha, shumë më të mëdha se të dy iterimet e mëparshme (+3.1). N2 (feta 70% + rafinim 30%) fitoi +6.9, N3 (50%/50%) +2.6. Dy ekzekutime me log të ngjitur nga përdoruesi (−6445.11, −6445.56) nuk kanë skedar JSON në dorë. Ndryshimi mes seed-eve është i madh, prandaj paralelizimi ndihmon. Kontroll me UDP-në zyrtare i fronti −6440.26: 0/100 shkelje, marzhet ≥223 km (rovers) dhe ≥292 (satelitë). Fronti N2 ende nuk është verifikuar me UDP zyrtare.
- **Rafinimi shton pak.** Në A shtoi rreth 1.4 pikë (−6423.64 në −6425.08) dhe ngeci pas rreth 20 minutash. Pjesa tjetër e 240 minutave të rafinimit nuk ndryshoi asgjë.
  Prandaj `--polish 0.1` do t'i jepte më shumë kohë eksplorimit.
- **Rregullimi best-so-far funksionon në UDP-në e vërtetë:** score-i final është i barabartë me best-so-far (−6425.081875).
- **Baza pymoo NSGA-II** dha −5986.8 me vetëm 1920 vlerësime. Ekzekutimet tona 300-minutëshe bëjnë mbi 1000 herë më shumë vlerësime
  (≈36000 gjenerata × 64 fëmijë), prandaj nuk është krahasim i drejtë dhe nuk provon që SMS-EMOA është më i mirë se NSGA-II.
  Krahasimi me të njëjtën kohë kërkon `notebooks/D_benchmark_algorithms.ipynb`.

### Krahasimi i algoritmeve me të njëjtën kohë (benchmark D: 20 min secili, 3 seed-e)
| Algoritmi | Mesatarja | Devijimi | Më i miri | Më i keqi |
|---|---|---|---|---|
| GA | −6364.45 | 10.7 | −6370.7 | −6352.1 |
| Memetic | −6354.12 | 10.1 | −6365.4 | −6345.9 |
| SMS-EMOA | −6351.22 | 14.6 | −6362.6 | −6334.8 |
| NSGA-II | −6349.55 | 27.9 | −6367.3 | −6317.4 |
| DE | −6338.55 | 12.5 | −6345.8 | −6324.1 |
| Random | −5870.00 | 6.5 | −5874.4 | −5862.5 |

Të gjitha algoritmet evolucionare janë rreth 470 pikë mbi random. GA doli i pari në mesatare, por dallimet midis GA, memetic, SMS-EMOA dhe NSGA-II (5 deri 15 pikë)
janë brenda zhurmës (devijim 10 deri 28, vetëm 3 seed-e). Matja është vetëm për 20 minuta; ekzekutimet e gjata (600 min) janë bërë vetëm me memetic,
kështu që nuk dimë nëse GA do të arrinte −6425 me të njëjtin buxhet.

### Krahasimi me konkursin (ESA Optimise leaderboard)
fcmaes −6466.645, ML Actonauts −6444.772, Team HRI −6382.697, theEs −6315.333, CGG −6270.739. Rezultati ynë −6425.08 është llogaritur me evaluatorin tonë (përputhet me UDP-në, diferenca 6e-16)
dhe nuk është dorëzuar në portal; po të pranohej njësoj do të ishte i treti në këtë problem.

- **Rafinimi:** në ekzekutimin 2 nga −6398.4 (fund i eksplorimit) në −6404.31 (më i miri gjatë rafinimit), final −6404.22; +5.6 pikë.

Leaderboard-i publik i ESA-s që gjeta më herët: fcmaes −6466.6, ML Actonauts −6444.8, Team HRI −6382.7. Këto vlera NUK janë
verifikuar nga burimi dhe portali Optimise nuk po lidhej, ndaj nuk ka renditje zyrtare. Nëse janë të sakta, −6404.2 do të vendosej
pas dy të parëve dhe përpara Team HRI.

## 4. Pse këta algoritme, dhe krahasimi
**Çka është e matur:** vetëm SMS-EMOA dhe versioni memetik janë ekzekutuar mbi UDP-në e vërtetë (shih seksionin 3).
Random, GA, DE dhe NSGA-II (versioni ynë) janë implementuar, por **nuk kanë matje me të njëjtën kohë** mbi problemin e vërtetë; vetëm baza pymoo NSGA-II është matur, me buxhet shumë më të vogël (shih seksionin 3). Prandaj nuk mund të thuhet me prova
që SMS-EMOA është më i miri; është zgjedhja ime për arsyet e mëposhtme (arsyetim, jo rezultat testimi):
- Score-i i sfidës është hipervolumi. SMS-EMOA heq në çdo hap pikën me kontributin më të vogël në hipervolum, pra optimizon
  drejtpërdrejt metrikën e vlerësimit. NSGA-II përdor distancën "crowding", që është një zëvendësues i tërthortë.
- Random Search nuk shfrytëzon strukturën e frontit; shërben si bazë krahasimi.
- GA dhe DE (pa prerjen me hipervolum) nuk kanë mekanizëm që të mbajë frontin e plotë me 100 zgjidhje drejt hipervolumit.
- Variablat e plota (S, P, F, rover-at) kërkojnë lëvizje të synuara (sweep, oracle), që algoritmet e përgjithshme nuk i kanë.

**Si të merret përgjigjja e matur:** ekzekuto `notebooks/D_benchmark_algorithms.ipynb` në Kaggle (Save & Run All). Ai ekzekuton të gjashtë
algoritmet me të njëjtën kohë dhe seed dhe shkruan `benchmark_results.csv`. Plotëso tabelën më poshtë me rezultatet.

| Algoritmi | Rezultati (15 min, seed 1) |
|---|---|
| Random Search | — |
| GA | — |
| DE | — |
| NSGA-II | — |
| SMS-EMOA | — |
| Memetik (SMS-EMOA + kërkim lokal) | — |

## 5. Kufizimet
- Qëllimi −6446 nuk u arrit (më i miri −6440.26; mungojnë ≈6 pikë). Rafinimi ngec shpejt (pas rreth 20 minutash nuk lëvizi më), por më shumë kohë eksplorimi ndihmoi: shih seksionin 3.
- Ekzekutimi final përdorte versionin pa best-so-far (rafinimi ra me 0.11 pikë). Versioni aktual i `solver.py` e ka rregulluar këtë (çdo raund nis nga versioni më i mirë), por rregullimi nuk është provuar ende mbi UDP-në e vërtetë.
- Krahasimi Random/GA/DE/NSGA-II nuk është kryer; vetëm SMS-EMOA/memetik është matur në ekzekutime të gjata.
- Vlerësuesi i shpejtë u verifikua kundrejt UDP-së në 2 pika provë (diferencë relative 6·10⁻¹⁶); `--verify` me më shumë pika e forcon pretendimin.
- Rezultatet vijnë nga një seed; dispersioni mes seed-eve nuk është matur.
- Hapat e mundshëm: ruajtje best-so-far, shumë seed-e me `--merge`, rinisje nga zona të ndryshme orbitash (e paprovuar).

## Verifikimi përfundimtar
`solution/submission_BEST_-6447.27.json` (bashkim i frontit N2 dhe N3): 100 vektorë, brenda kufijve, 100 unikë. Me `udp.fitness` zyrtare në Kaggle: 0/100 shkelje, marzhi i rovers ≥223 km, i satelitëve ≥311 km, score −6447.272375 (hipervolumi llogaritur me kod të thjeshtë Python, jo `pygmo`). Rezultati nuk është dorëzuar ende në portalin ESA nga ne.
