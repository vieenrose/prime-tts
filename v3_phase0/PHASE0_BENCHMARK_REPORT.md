# PrimeTTS v3 (`PrimeCALM-16k`) — Phase 0 : rapport de vitesse

## 1. Verdict

**GO sur la vitesse**, pour v3 `primary`, 1 pas LSD, texte découpé en propositions. Toutes les cibles
fixées sont tenues, fp32 comme int8, en flux unique.

| cible | seuil | mesuré, v3 `primary` fp32, pire cas des 3 énoncés | résultat |
|---|---|---|---|
| Nano, RTF 2T (G2P compris) | ≤ 0,65 | 0,400 | **PASS** |
| Nano, RTF 4T | ≤ 0,40 | 0,332 | **PASS** |
| Nano, plus rapide que v2.1 complet | strictement | 0,400 contre 0,934 à 1,177 (2T) ; 0,332 contre 0,534 à 0,642 (4T) | **PASS** |
| Nano, TTFA | ≤ 250 ms | 130 ms (2T), 86 ms (4T) | **PASS** |
| Spark, RTF 1T | ≤ 0,20 | 0,059 | **PASS** |
| Spark, RTF 4T | ≤ 0,08 | 0,040 | **PASS** |
| Spark, TTFA | ≤ 80 ms | 18 ms | **PASS** |
| Spark, pic RSS | ≤ 180 Mo | 168 Mo (1T), 165 Mo (4T) | **PASS** |

Conditions attachées à ce GO :

1. **Le découpage est obligatoire.** Sans lui, le TTFA du paragraphe long atteint 1 014 ms sur Nano 2T
   (561 ms en 4T) : la cible n'est pas tenue.
2. **4 flux sur Nano : passer en int8.** En fp32, le pire RTF est 1,010 ; en int8, 0,509. La projection GPU
   du §4 reste une estimation.
3. **La marge la plus faible est le Nano 4T** : 0,332 pour un seuil de 0,40 (17 %), avec un frontend encore
   simplifié (§7).
4. **Le gain sur v2.1 n'est pas universel.** Sur Spark en 4T, v2.1 a un meilleur débit (RTF 0,029 à 0,031)
   que v3 fp32 (0,039 à 0,040) ; seul v3 int8 le dépasse (0,020). Le TTFA de v3 reste très inférieur.
5. La qualité de l'int8 sur un modèle entraîné reste à vérifier avant d'en faire le format de production.

La variante `slim` gagne environ 14 à 16 % de RTF en fp32 sur Nano. Rien ici n'impose de la choisir : `primary`
passe déjà. Deux pas LSD coûtent environ 3 à 6 % de plus qu'un seul sur Nano.

Ce que ce verdict ne dit pas : le modèle n'est **pas entraîné**. Il mesure la vitesse et la mémoire d'une
architecture à la bonne forme, pas la qualité audio, ni la capacité de la tête pointeur à aligner, ni le
nombre d'étapes LSD nécessaire.

## 2. Protocole

- Trois énoncés zh-TW + anglais (`utterances.tsv`) : court (38 frames, 3,04 s), moyen (125 frames, 10 s),
  long (312 frames, 24,96 s). 3 chauffes puis 10 mesures ; les valeurs sont des médianes.
- v3 : `runner.c` (frontend C + onnxruntime C API 1.20.1, aucun Python par frame). Le pointeur de phones et le
  nombre de frames sont imposés.
- v3 découpe le texte en propositions (première ≈ 8 unités, suivantes ≈ 24), chacune repartant du même préfixe
  `.pvoice`. La ligne « sans découpage » montre l'effet de ce choix.
- v2.1 : ONNX publié (mêmes MD5 sur les trois cartes), pipeline Python sans torch de la démo Jetson
  (g2pw_int8 + g2p_en), en requête unique, découpé par phrases, et acoustique seul.
- RTF = temps de calcul / durée audio. TTFA = délai jusqu'au premier bloc audio.
- Les durées audio de v2.1 (2,62 / 8,62 / 24,21 s) diffèrent un peu de celles de v3 ; le RTF normalise.

### Paramètres mesurés

| bloc | `primary` | `slim` |
|---|---|---|
| G2P (désambiguïsation des polyphones) | 2 146 329 | 2 146 329 |
| encodeur de phones | 1 266 944 | 938 496 |
| backbone AR | 22 960 899 | 16 928 259 |
| tête LSD | 1 908 256 | 1 875 488 |
| décodeur `PrimeDec-16k` | 3 455 752 | 3 455 752 |
| **total** | **31 738 180** | **25 344 324** |

Parité vérifiée : cache KV pas à pas contre préremplissage, écart max 1,9e-6 ; décodeur en flux contre calcul
d'un bloc, écart max 3,0e-8.

La part de caractères polyphones mesurée avec la table de g2pw est de **46 %** sur le texte long (49 sur 106),
et non les ~20 % supposés au départ.

### Machines

| machine | CPU utilisé | remarques |
|---|---|---|
| DGX Spark | Cortex-X925 à 3,9 GHz ; 1T = cpu 5, 4T = cpu 5-8 | hôte partagé, voir §8 |
| Jetson Nano Gen-1 | 4× A57 à 1,43 GHz ; 2T = cpu 2,3 | `schedutil`, `jetson_clocks` non lancé (root) |
| Amlogic S905X5 | 4× A510 à 2,4 GHz max ; 1T = cpu 3, 2T = cpu 2,3 | `schedutil`, `audioserver` laissé actif |

## 3. DGX Spark

**1 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.092 | 0.098 | 0.105 | 242 | 843 | 2548 | 709 |
| v2.1 complet, par phrases | 0.092 | 0.096 | 0.100 | 243 | 377 | 456 | 709 |
| v2.1 acoustique seul | 0.082 | 0.080 | 0.081 | 214 | 687 | 1949 | 334 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.059 | 0.059 | 0.059 | 18 | 17 | 17 | 168 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.055 | 0.055 | 0.056 | 22 | 21 | 21 | 168 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.061 | 0.062 | 0.063 | 19 | 17 | 17 | 168 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.058 | 0.059 | 0.059 | 23 | 22 | 21 | 164 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.026 | 0.026 | 0.027 | 7 | 6 | 6 | 94 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.029 | 0.029 | 0.030 | 7 | 7 | 7 | 102 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.047 | 0.047 | 0.048 | 14 | 13 | 13 | 140 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.023 | 0.023 | 0.024 | 6 | 5 | 5 | 88 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.058 | 0.059 | 0.063 | 18 | 48 | 125 | 176 |

**4 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.030 | 0.029 | 0.031 | 78 | 252 | 754 | 686 |
| v2.1 complet, par phrases | 0.031 | 0.030 | 0.031 | 80 | 119 | 141 | 686 |
| v2.1 acoustique seul | 0.025 | 0.023 | 0.023 | 65 | 200 | 558 | 331 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.039 | 0.039 | 0.040 | 7 | 7 | 7 | 165 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.036 | 0.037 | 0.037 | 10 | 9 | 9 | 169 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.043 | 0.043 | 0.043 | 7 | 7 | 7 | 167 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.039 | 0.040 | 0.040 | 10 | 10 | 10 | 168 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.020 | 0.020 | 0.021 | 4 | 4 | 4 | 96 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.024 | 0.024 | 0.024 | 4 | 4 | 4 | 96 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.032 | 0.032 | 0.032 | 6 | 5 | 5 | 151 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.018 | 0.018 | 0.018 | 4 | 3 | 3 | 90 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.039 | 0.040 | 0.042 | 7 | 16 | 39 | 175 |

## 4. Jetson Nano Gen-1

**2 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.934 | 1.057 | 1.177 | 2451 | 9113 | 28494 | 695 |
| v2.1 complet, par phrases | 0.945 | 1.020 | 1.095 | 2480 | 3921 | 5160 | 695 |
| v2.1 acoustique seul | 0.708 | 0.694 | 0.697 | 1857 | 5988 | 16878 | 335 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.394 | 0.395 | 0.400 | 130 | 122 | 124 | 170 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.364 | 0.366 | 0.370 | 155 | 146 | 148 | 179 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.418 | 0.418 | 0.423 | 133 | 124 | 127 | 167 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.385 | 0.387 | 0.391 | 157 | 148 | 150 | 168 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.245 | 0.246 | 0.249 | 90 | 84 | 86 | 100 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.268 | 0.269 | 0.272 | 92 | 86 | 88 | 98 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.334 | 0.335 | 0.339 | 104 | 98 | 98 | 151 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.224 | 0.226 | 0.229 | 74 | 69 | 70 | 95 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.390 | 0.398 | 0.424 | 130 | 374 | 1014 | 182 |

**4 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.534 | 0.579 | 0.642 | 1402 | 4997 | 15538 | 709 |
| v2.1 complet, par phrases | 0.549 | 0.570 | 0.614 | 1441 | 2198 | 2905 | 709 |
| v2.1 acoustique seul | 0.409 | 0.393 | 0.398 | 1074 | 3389 | 9638 | 339 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.328 | 0.329 | 0.332 | 86 | 80 | 81 | 172 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.301 | 0.302 | 0.302 | 107 | 101 | 99 | 173 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.345 | 0.344 | 0.342 | 87 | 81 | 79 | 189 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.320 | 0.321 | 0.324 | 109 | 103 | 104 | 188 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.208 | 0.209 | 0.212 | 60 | 56 | 57 | 100 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.227 | 0.228 | 0.231 | 62 | 58 | 59 | 98 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.281 | 0.282 | 0.286 | 69 | 65 | 65 | 148 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.192 | 0.193 | 0.196 | 50 | 48 | 48 | 92 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.327 | 0.334 | 0.353 | 86 | 221 | 561 | 188 |

### 4 flux simultanés (mesuré, 4 processus × 1 thread)

| configuration | énoncé | flux | RTF par flux (moy. / pire) | TTFA ms (moy. / pire) | débit agrégé (s audio / s) | RSS max par flux (MB) |
|---|---|---|---|---|---|---|
| conc4-primary | short | 4 | 0.981 / 0.993 | 386 / 436 | 4.08 | 183 |
| conc4-primary | medium | 4 | 0.985 / 0.998 | 392 / 410 | 4.06 | 183 |
| conc4-primary | long | 4 | 0.996 / 1.010 | 403 / 409 | 4.02 | 183 |
| conc4-primary-int8 | short | 4 | 0.498 / 0.499 | 175 / 177 | 8.03 | 106 |
| conc4-primary-int8 | medium | 4 | 0.498 / 0.500 | 177 / 183 | 8.03 | 106 |
| conc4-primary-int8 | long | 4 | 0.505 / 0.509 | 184 / 185 | 7.92 | 106 |
| conc4-slim-int8 | short | 4 | 0.439 / 0.441 | 138 / 140 | 9.12 | 97 |
| conc4-slim-int8 | medium | 4 | 0.440 / 0.441 | 137 / 143 | 9.10 | 97 |
| conc4-slim-int8 | long | 4 | 0.447 / 0.449 | 144 / 147 | 8.96 | 97 |

- fp32 `primary` atteint tout juste le temps réel (pire RTF 1,010) : **inutilisable à 4 flux**. Le ralentissement
  par rapport à un flux isolé suggère une saturation de la bande passante mémoire (non mesurée directement).
- int8 `primary` tient 4 flux à RTF ≈ 0,50 (≈ 8 s d'audio par seconde), TTFA ≤ 185 ms.

### Projection CPU + GPU Maxwell (sm_53) — **estimation, rien n'a été mesuré sur GPU pour v3**

Hypothèses : G2P sur CPU ; backbone, LSD et décodeur sur GPU avec les 4 flux groupés dans chaque noyau ;
≈ 34 M MAC par frame et par flux (≈ 3,4 GFLOP/s pour 4 flux) ; 92 Mo de poids fp32 relus à chaque pas groupé ;
débits tirés de `bench/gpu/RESULTS.md` (62 GFLOP/s en GEMM fp32 à grands blocs, 8,3 Go/s, 26 µs par lancement).

| poste par frame de 80 ms (4 flux) | ms estimées |
|---|---|
| lecture des poids | ≈ 11 |
| calcul (au pic mesuré) | ≈ 4 |
| lancements (~80 noyaux) | ≈ 2 |

Cela donne un RTF GPU de l'ordre de **0,2** pour les 4 flux ; la fourchette prudente est 0,15–0,35, car de si
petits lots sont loin des blocs de GEMM mesurés. Repère mesuré sur la même carte : le runtime CUDA de v2.1
(`custom-runtime`) traite 4 requêtes de 3,62 s en 1,78 s (8,1× temps réel). L'int8 CPU de v3 atteint déjà ≈ 8×
avec onnxruntime, sans noyau sur mesure. Un runtime GPU pour v3 reste à écrire.

## 5. S905X5 (`x5`, Cortex-A510)

Carte ajoutée en cours de phase ; aucune cible n'était fixée pour elle. À titre indicatif, v3 `primary` fp32
découpé resterait sous les seuils du Nano (RTF ≤ 0,251 en 2T et ≤ 0,256 en 4T, TTFA ≤ 140 ms de 1T à 4T).
Le fp32 ne gagne presque rien entre 2T et 4T. À 4 flux, fp32 `primary` tient le temps réel (pire RTF 0,700) et
int8 descend à un pire RTF de 0,377. Le NPU ADLA n'a pas été testé. `runner` est le binaire compilé sur le Nano
(`-mcpu=cortex-a57`, sans `i8mm`) ; la carte n'a pas de compilateur.

**1 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.831 | 0.928 | 1.009 | 2180 | 8005 | 24416 | 660 |
| v2.1 complet, par phrases | 0.830 | 0.889 | 0.938 | 2177 | 3465 | 4272 | 660 |
| v2.1 acoustique seul | 0.703 | 0.708 | 0.721 | 1845 | 6103 | 17449 | 325 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.270 | 0.275 | 0.269 | 122 | 111 | 110 | 170 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.254 | 0.255 | 0.254 | 140 | 128 | 129 | 168 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.288 | 0.289 | 0.287 | 124 | 113 | 114 | 166 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.260 | 0.259 | 0.259 | 140 | 128 | 129 | 170 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.177 | 0.178 | 0.186 | 61 | 57 | 58 | 95 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.199 | 0.198 | 0.203 | 63 | 57 | 59 | 95 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.230 | 0.230 | 0.233 | 97 | 87 | 88 | 148 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.158 | 0.163 | 0.166 | 50 | 47 | 47 | 88 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.273 | 0.280 | 0.300 | 124 | 359 | 988 | 176 |

**2 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.560 | 0.599 | 0.651 | 1470 | 5163 | 15770 | 703 |
| v2.1 complet, par phrases | 0.565 | 0.587 | 0.622 | 1482 | 2302 | 2838 | 703 |
| v2.1 acoustique seul | 0.492 | 0.485 | 0.490 | 1292 | 4180 | 11865 | 331 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.246 | 0.246 | 0.251 | 83 | 76 | 79 | 164 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.225 | 0.224 | 0.233 | 97 | 90 | 93 | 164 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.257 | 0.258 | 0.261 | 85 | 78 | 80 | 166 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.242 | 0.243 | 0.247 | 101 | 94 | 96 | 169 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.172 | 0.172 | 0.168 | 45 | 42 | 42 | 94 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.182 | 0.182 | 0.185 | 46 | 43 | 43 | 96 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.214 | 0.215 | 0.219 | 66 | 61 | 62 | 140 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.151 | 0.151 | 0.153 | 39 | 37 | 36 | 90 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.239 | 0.246 | 0.263 | 84 | 238 | 644 | 180 |

**4 thread(s)**

| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |
|---|---|---|---|---|---|---|---|
| v2.1 complet, 1 requête | 0.370 | 0.381 | 0.411 | 971 | 3289 | 9941 | 712 |
| v2.1 complet, par phrases | 0.381 | 0.390 | 0.397 | 999 | 1523 | 1841 | 712 |
| v2.1 acoustique seul | 0.310 | 0.304 | 0.308 | 813 | 2624 | 7451 | 325 |
| v3 primary fp32, 1 pas LSD, émission 1 | 0.245 | 0.253 | 0.256 | 54 | 52 | 53 | 170 |
| v3 primary fp32, 1 pas LSD, émission 2 | 0.227 | 0.230 | 0.231 | 71 | 67 | 68 | 166 |
| v3 primary fp32, 2 pas LSD, émission 1 | 0.284 | 0.286 | 0.287 | 58 | 55 | 56 | 165 |
| v3 primary fp32, 2 pas LSD, émission 2 | 0.241 | 0.243 | 0.248 | 72 | 68 | 70 | 164 |
| v3 primary int8, 1 pas LSD, émission 1 | 0.163 | 0.166 | 0.169 | 36 | 34 | 35 | 99 |
| v3 primary int8, 2 pas LSD, émission 1 | 0.177 | 0.179 | 0.179 | 37 | 35 | 35 | 95 |
| v3 slim fp32, 1 pas LSD, émission 1 | 0.216 | 0.219 | 0.220 | 46 | 42 | 43 | 148 |
| v3 slim int8, 1 pas LSD, émission 1 | 0.155 | 0.155 | 0.154 | 32 | 30 | 30 | 88 |
| v3 primary fp32, 1 pas LSD, émission 1, sans découpage | 0.260 | 0.268 | 0.270 | 58 | 146 | 381 | 179 |

### 4 flux simultanés

| configuration | énoncé | flux | RTF par flux (moy. / pire) | TTFA ms (moy. / pire) | débit agrégé (s audio / s) | RSS max par flux (MB) |
|---|---|---|---|---|---|---|
| conc4-primary | short | 4 | 0.576 / 0.694 | 273 / 333 | 7.04 | 183 |
| conc4-primary | medium | 4 | 0.577 / 0.700 | 242 / 302 | 7.03 | 183 |
| conc4-primary | long | 4 | 0.559 / 0.600 | 237 / 277 | 7.16 | 183 |
| conc4-primary-int8 | short | 4 | 0.304 / 0.369 | 96 / 122 | 13.34 | 100 |
| conc4-primary-int8 | medium | 4 | 0.309 / 0.377 | 90 / 113 | 13.14 | 100 |
| conc4-primary-int8 | long | 4 | 0.298 / 0.312 | 90 / 107 | 13.44 | 100 |
| conc4-slim-int8 | short | 4 | 0.275 / 0.341 | 77 / 95 | 14.79 | 93 |
| conc4-slim-int8 | medium | 4 | 0.279 / 0.346 | 71 / 90 | 14.57 | 93 |
| conc4-slim-int8 | long | 4 | 0.259 / 0.269 | 68 / 75 | 15.48 | 93 |

## 6. Détail par composant (énoncé long, v3, 1 pas LSD, émission 1)

| machine | modèle | threads | frontend ms | prefill ms | pas ms/frame | LSD ms/frame | décodeur ms/frame | total ms |
|---|---|---|---|---|---|---|---|---|
| Spark | primary fp32 | 1 | 5.8 | 130 | 3.21 | 0.27 | 0.89 | 1479 |
| Spark | primary int8 | 1 | 4.2 | 42 | 0.98 | 0.26 | 0.78 | 672 |
| Spark | slim fp32 | 1 | 5.9 | 95 | 2.39 | 0.27 | 0.88 | 1193 |
| Spark | slim int8 | 1 | 4.2 | 32 | 0.77 | 0.25 | 0.76 | 590 |
| Spark | primary fp32 | 4 | 2.4 | 44 | 2.26 | 0.20 | 0.60 | 989 |
| Spark | primary int8 | 4 | 3.7 | 19 | 0.82 | 0.19 | 0.57 | 512 |
| Spark | slim fp32 | 4 | 2.4 | 33 | 1.72 | 0.20 | 0.59 | 809 |
| Spark | slim int8 | 4 | 3.7 | 15 | 0.67 | 0.19 | 0.56 | 456 |
| Nano | primary fp32 | 2 | 41.7 | 974 | 20.30 | 1.77 | 7.00 | 9974 |
| Nano | primary int8 | 2 | 45.1 | 640 | 9.08 | 1.79 | 7.03 | 6222 |
| Nano | slim fp32 | 2 | 41.3 | 749 | 16.09 | 1.77 | 7.01 | 8463 |
| Nano | slim int8 | 2 | 45.1 | 494 | 7.79 | 1.76 | 7.16 | 5715 |
| Nano | primary fp32 | 4 | 28.5 | 598 | 17.47 | 1.57 | 5.79 | 8278 |
| Nano | primary int8 | 4 | 35.1 | 381 | 8.41 | 1.58 | 5.76 | 5287 |
| Nano | slim fp32 | 4 | 28.5 | 457 | 14.15 | 1.55 | 5.87 | 7145 |
| Nano | slim int8 | 4 | 35.1 | 301 | 7.31 | 1.56 | 5.83 | 4893 |
| S905X5 | primary fp32 | 1 | 38.2 | 896 | 12.15 | 1.10 | 5.52 | 6718 |
| S905X5 | primary int8 | 1 | 29.2 | 425 | 6.51 | 1.20 | 5.82 | 4643 |
| S905X5 | slim fp32 | 1 | 39.7 | 697 | 9.71 | 1.11 | 5.60 | 5808 |
| S905X5 | slim int8 | 1 | 29.4 | 331 | 5.38 | 1.16 | 5.63 | 4134 |
| S905X5 | primary fp32 | 2 | 28.3 | 618 | 12.02 | 1.20 | 4.96 | 6256 |
| S905X5 | primary int8 | 2 | 25.4 | 279 | 6.54 | 1.18 | 4.84 | 4193 |
| S905X5 | slim fp32 | 2 | 27.5 | 470 | 10.01 | 1.16 | 4.89 | 5456 |
| S905X5 | slim int8 | 2 | 26.5 | 230 | 5.28 | 1.13 | 5.09 | 3824 |
| S905X5 | primary fp32 | 4 | 20.9 | 382 | 13.26 | 1.28 | 4.84 | 6380 |
| S905X5 | primary int8 | 4 | 24.5 | 207 | 6.77 | 1.31 | 4.78 | 4210 |
| S905X5 | slim fp32 | 4 | 20.4 | 298 | 10.86 | 1.27 | 4.65 | 5492 |
| S905X5 | slim int8 | 4 | 24.6 | 165 | 5.76 | 1.29 | 4.77 | 3853 |

## 7. Limites

- Poids aléatoires ; pointeur et durées imposés.
- `text_norm` C minimal ; les mots anglais hors dictionnaire sont épelés au lieu de passer par un seq2seq. Le
  frontend réel de v3 coûtera donc plus cher que celui mesuré ici.
- `.pvoice` produit à partir de latents aléatoires : seuls sa forme et son coût sont significatifs.
- Le découpage en propositions est ce qui rend le TTFA plat. Son effet sur la prosodie est inconnu.
- « int8 » = quantification dynamique d'onnxruntime (backbone et G2P seulement). Le noyau Q8_0 C/NEON
  (facultatif) n'a pas été écrit.
- ORT choisit ses noyaux à l'exécution : sur x5, les noyaux `i8mm` peuvent être pris même si rien n'est compilé
  avec `+i8mm`. `int8check.py` : 0 écart sur 100 essais `MatMulInteger`, sur les 4 cœurs (`ConvInteger` non
  testé).
- v2.1 est mesuré avec un frontend Python ; son RSS et son temps de frontend incluent ce coût.

## 8. Conditions sur le DGX Spark

- Le DGX Spark était un hôte partagé avec d'autres charges concurrentes pendant la session de mesure ;
  `guard.sh` a maintenu un plancher mémoire de 4 Gio. Les écarts fins entre configurations Spark sont
  à prendre avec prudence.

## 9. Reproduire

Voir [README.md](README.md). Tableaux du rapport : `python3 fill_report.py`. Données brutes : `results/*.jsonl` ; tableaux complets :
`python3 summarize.py results/*.jsonl`.
