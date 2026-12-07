# Perturb-seq, predicting gene effects against simple baselines

**Main file: [notebooks/01_norman_perturbation_baselines.ipynb](notebooks/01_norman_perturbation_baselines.ipynb)**

## In a nutshell, what I've been able to learn and observe for now

On the CRISPRa Perturb-seq data of Norman et al. (K562 cells, 105 single and 131 double perturbations in my version of the file), **none of my models in fact beats the mean effect of the other perturbations for a gene it has never seen, by a margin that matters**. As a matter of fact, the ridge is slightly worse than the mean (L2 0,0707 against 0,0699 for the mean on the same perturbations, over 20 splits) and does the same with shuffled descriptions of the gene (0,0710)! Changing the description of the gene (co-expression, NMF, effect profile) and the model (I tried many simple ones, ridge, nearest neighbours and extra trees, kernel ridge and reduced rank ridge also tried) gains about 0,0005 at best, and the input gene embeddings of the pretrained models scGPT and Tahoe-x1 (frozen and reduced by a PCA) give no clear gain either.

For doubles, the sum of the two single effects is already strong (median Pearson 0,91, L2 0,064 against 0,143 for no change), but 127 of the 131 pairs are beyond noise, so the sum is a strong baseline but not an exact one. A learned correction on top lowers the L2 below the plain sum in every repeat (0,0623 to 0,0541 on unseen genes, about half of it from the global rescale), it is a small gain. The third question is left for the next versions (I'll update more regularly through gits and pushs)

---

Dear reader,

Here is my first github project. For some context, I am currently studying in the first year of the **Data & AI master at École Polytechnique** (X-HEC), and what I really want to work on now is **AI applied to health and biology, particularly oncology**. While doing some research on topics such as single-cell that I have been discovering notably through calls with alumni working in this field, I've discovered this paper from Ahlmann-Eltze, Huber and Anders in Nature Methods (2025), where they show that deep learning models that predict the effect of gene perturbations **do not yet beat simple linear baselines**. I found that extremely engaging ! and also appealing since the simple approaches that hold up best run on my own laptop!! From the paper I decided to keep one main idea, that **before trusting a model, you should compare it with a very simple baseline** and to try and apply to a dataset they use in the paper (Norman et al. 2019, CRISPRa Perturb-seq in K562 cells) what we've been learning in ML/python/statistical classes to a biological project. 

This is the first out of two repositories. The second one I have worked on afterwards starts from microscopy images (Cell Painting) instead of gene expression, and asks whether what a model reads in the images is truly the biology of the knocked-out gene or some sort of nuisance (position on the plate, well, batch etc.)

**Why there is only one commit:** If you are reading this file, it's most probably because I have contacted you to apply for an internship (and that I'm very motivated!), I don't really know who else would be reading this tbh! I have been working on this project on my own computer alongside my courses for the last several months, without git, to start applying what I was learning in class to my topic of interest, and I am only putting it on GitHub now since I am applying for internships, so I am fully aware that GitHub cannot show how the project grew step by step. However the notebook keeps that order instead (each section starts from the previous result). I also tried to be **very transparent about how I used AI, Claude Sonnet 5.5 for this project**, so that the repository truly reflects my own work. [AI_USAGE.md](AI_USAGE.md) says, for every section and every file, what is mine and what was made with Claude, and the notebook also says it under the sections concerned!

**This is a first version:** I still haven't answered the third question out of the three and will bring progressive updates to this notebook soon, most probably after exam-weeks are over!

## Three questions after reading the publication (notebooks/01_norman_perturbation_baselines.ipynb)

Here are the main three questions I've decided to follow after the reading of the publication and the first analyses of the Norman dataset, that have been the backbone of this project, this version of the project currently gives an answer to the first two: 

1. For a single perturbation the model has never seen, **does anything beat the average effect of the training perturbations?** (sections 1, 2, 5, 6, and the gene vectors of the pretrained models scGPT and Tahoe-x1 in 6a and 6b)
2. For a pair of perturbations, **how well does the sum of the two single effects predict the double**, and can a model learn what the sum misses? (sections 3, 3a, 3b, 4)
3. Is there a structure in the effects (per gene, per size of effect, per group of genes) that a model could use, or is what it gains explained by a constant that ignores the perturbation? **Not answered in this first version**, it will be the subject of the next versions (next gits and pushes).

In most sections the order is the same: the question, the model, the constant that ignores the perturbation, the same model with shuffled descriptions, and a reading of the result written after the numbers

### My intuitions, and how I applied scientific reasoning to them

I had read the paper before starting, so I sort of cheated here as I knew the published result (simple baselines are hard to beat), but I did not want to just repeat it or take it for granted! Some of these intuitions were there from the start and are what motivated the project once I had read the paper. Others appeared along the way, after reading previous results, inside the questions I had asked myself at the beginning, and they are what made the project move forward and build its structure step by step, one section after the other. Each intuition below is turned into a question **that can be tested, and that can be proven to be wrong (important refutability cf. Karl Popper), as it has sometimes been the case**, with usually the same method, a simple baseline to compare with, a shuffled control, perturbations hidden from the model, many random splits instead of one, and a noise test before reading anything as an effect.

| My intuition | How I turned it into a test | What I found |
|---|---|---|
| *at the start* A learned model is expected not to beat the mean effect for a gene it has never seen (as the paper says), but I wanted to see it on my own laptop and see by how much. My H0 here is that a learned model does not beat the mean effect, and it goes through all the project | Hidden perturbations, 20 random splits, and the same model on shuffled descriptions | Ridge 0,0707 against 0,0699 for the mean on the same perturbations, shuffled 0,0710 (20 splits), no real gain. In section 6 the best combination is 0,0694 to 0,0697 against 0,0706 |
| *at the start also* Genes that react alike when the others are switched on (similar columns of the table) might act alike when switched on (similar rows), so the table could be read the other way round | A direct check on the pairs of switched-on genes, then the ridge on hidden perturbations | False in its simplest form! the effect of A on B does not predict the effect of B on A, over 5 151 pairs of genes the correlation between "A on B" and "B on A" is 0,003, and the ridge on the description of the column does not beat the mean |
| *along the way* The switched-on gene could be the one that changes the most in its own row | The rank of the switched-on gene, for every single perturbation. | Only partly true. Its median rank is 15,5 among 33 694 genes (quartiles 3 and 165), so usually near the top but not always first |
| *also along the way* The size of the effect of a perturbation might be predictable from the description of its gene, with the tools of my courses. My worry here was leakage, the description of the gene is computed once on all the perturbations, so the test perturbations are not fully hidden and the scores are optimistic | 5 fold cross validation on 102 perturbations, several models against a constant | No! R2 of the constant -0,091, ridge with GridSearchCV -0,130, linear regression -0,309, trees -0,673 and -1,791, random forest -0,153, gradient boosting -0,275, so nothing is above the constant. Without removing the own entry of the gene description, the forest (0,049) and the boosting (0,132) look above 0, but this is an artifact |
| *along the way also also* Gene vectors from big pretrained models might carry knowledge a simple description does not? Two worries came with it. One is leakage; scGPT and Tahoe-x1 may have been pretrained on K562 or Norman cells, which would inflate any gain (I was not able to check). The other goes the opposite way, a gene seen in few cells gets a vector that says close to nothing, so a null result may only mean that the model does not know these genes | The same ridge with the real and the shuffled vectors, on the same 20 splits | Not on this task. scGPT 0,0672 to 0,0680 against 0,0678 for the mean, Tahoe-x1 0,0694 to 0,0701 against 0,0693, and the shuffled vectors are about the same for Tahoe-x1 and a little worse for scGPT (0,0684 against 0,0672 for the best setting), a gap of the same order as the best of section 6 |
| *back at the start* The sum of two single effects should be a good prediction of the double!! | Compare it with "no change" on the 131 doubles | True, and hard to beat. Median L2 0,0638 against 0,1427 for no change, and it is closer for 121 of the 131 pairs |
| *also along the way also also* My first measure of interaction (a ratio of the double to 1) should tell which pairs interact | Calibrate it against pseudo pairs of control cells, where there is no interaction by construction | The first version compared the double to the sum through one ratio, read against 1 meaning exactly additive. The problem was that nothing told me how far from 1 a ratio has to be to be more than noise, since each effect is only a mean over a few hundred cells. So I replaced it by a test of the gap between the double and the sum against the noise of the cells (the idea is mine, the statistic and the code were made with Claude) -> 127 of the 131 pairs are beyond noise |
| *along the way* A model might learn what the sum misses | Scaled sum plus ridge, on splits that hide whole genes | Only a little. The L2 goes from 0,0623 to 0,0541 on unseen genes and from 0,0643 to 0,0530 on random pairs, and it beats the plain sum in 100% of the repeats (random pairs are 5 folds, unseen genes 10 repeats on the same 131 pairs, so these are not independent tests). Careful here, the global rescale alone already takes the sum to 0,0603 and 0,0602, so the ridge itself removes about 10 to 12% more of the error (on the medians), and against the scaled sum alone it does not win in every repeat on unseen genes. The MLP helps less :/ (on random pairs only, on unseen genes it does not help) |

## How I know whether a model really works, some safety rules throughout the project

- **The test is on things the model never saw:** Whole perturbations are hidden, never only some cells of them. For doubles, the split that hides genes puts every pair that touches a hidden gene in the test set. Otherwise the model would be scored on genes it already met in other pairs.
- **A constant is the opponent:** For singles, it is logically the mean of the training perturbations. For doubles, the sum, and no change as a floor!
- **A shuffled control:** The same model is fed descriptions shuffled between genes. If it does as well, the description carries absolutely nothing.
- **Many splits, not one:** 20 random splits for singles, 5 folds (random pairs) and 10 repeats (unseen genes) for doubles. In fact a good number on one split can be bad luck.
- **A cheat as a reference:** The oracle copies the training perturbation closest to the true answer (L2 0,0558). It suggests that a better neighbour may exist (it is optimistic, since it also fits the noise of the observed row, but does not show that the gene description can find it however!!
- **Residual Pearson:** The correlation between observed and predicted effect once the mean of the training perturbations is removed from both, so a model gets no credit for predicting what all perturbations share
- **Unit tests** on small cases where the answer is known (a planted signal is found, shuffled labels fall to chance), so that the functions do what the notebook says (13 tests, run with pytest, some I wrote, some I asked AI to build for me, see AI Usage).

## What went wrong at some point :/

- **No GPU:** First of all, the paper compares deep models trained on a GPU. I could not run any at first, so the only deep models here are tables of frozen gene vectors (I had never used that, so this was discovery) that I read from the weight files of scGPT and Tahoe-x1. I have since seen that Kaggle for instance offers some free GPU time, so I will be able to try more complex things later!!
- **What the pretrained vectors may hide:** Two intuitions I wasn't able to test: the pretraining of scGPT and Tahoe-x1 may contain K562 or Norman cells (leakage, which would inflate a gain, there is no gain here however ahah, but I did not check it), and a gene that the model has seen in few cells gets a vector that says close to nothing, so a null result may mean that the model does not know these genes.
- **The genes I score are chosen with the test:** The 2 000 most variable genes are picked over all the single perturbations, hidden ones included, so even the absolute L2 values are a bit optimistic (the same for the mean and the models).
- **I cannot reproduce the numbers of the paper, and I do not replicate it:** In the paper the results on single perturbations use the Replogle and Adamson data, and Norman is used for the doubles. The L2 of the paper is computed on the 1 000 most expressed genes, mine on the 2 000 most variable ones. So I borrow the idea of the baselines, not their experiment. The paper counts 287 perturbations, my file (the scPerturb version) has 236, and Ahlmann-Eltze et al. use another one (100 singles, 124 doubles, 19 264 genes). I also do not know if my 131 doubles are the pairs picked by Norman et al. (I do not have their list), so I compare the direction of the conclusions, not the exact values.
- **The files are too big:** My first version tried loading the whole file in the notebook (111 445 cells by 33 694 genes). It did not hold, so the files are now read by blocks into small caches written by scripts, a solution made with Claude (see AI Usage).
- **Some mistakes I caught along the way:** My first measure of interaction (a ratio read against 1) could not tell a real gap from noise, so I replaced it by the noise test. The ridge on the size of the effect (section 5) also picks the edge of its grid, so it is a constant! The description of the gene in section 5 is computed on all the perturbations, which is optimistic. The oracle is an optimistic reference that cheats (it picks the closest training perturbation with the answer in hand, so it also fits the noise), not an upper bound nor a proof that the description could find a similar perturbation, at first I did not truly understand how to build an Oracle.
- **The constant baseline is not the same number in every section:** The mean baseline is scored on the perturbations of each section, which are not always the same (0,0699 in section 5b, 0,0706 in section 6), so I compare a model with the mean only inside a section. Section 6 scores everything on the same 102 perturbations. At first, I wasn't distinguishing enough this. 
- **What the test of the own entry showed:** Another mistake I made, I had to remove from the description of each training gene the entry that comes from its own perturbation, so that all the descriptions are built the same way (info was in train and not in test). The ridge goes from 0,0713 to 0,0707, still above the mean (0,0699 on the same perturbations), it beats the mean on 41 % of the hidden perturbations (46 % before), and its residual correlation goes from 0,024 to -0,018, the same as the shuffled ridge. So the flaw does not explain the result, and I kept section 1 as it was. But the same flaw had made another result look better than it was, and I corrected it: on the size of the effect (section 5) the random forest and the gradient boosting fall from 0,049 and 0,132 to -0,153 and -0,275, so nothing is above the constant. Section 6 then uses the description without this entry.

**Exemples of where my courses came in:** Train and test splits and cross validation, ridge, trees and forests, Pipeline with GridSearchCV, and the SVD seen in class (the PCA of the gene description is checked against it in section 1). Section 5 applies them to the size of the effect and the result is that they predict nothing of it. The hypothesis test of 3b uses the logic of my class (H0, statistic, p value), with a simulated null because the genes are correlated, and the correction for many tests (Benjamini-Hochberg) taken from the papers.

## What I would like to try next

Answer question 3 at first, whether the small gains are more than a direction shared by all perturbations, how the pairs that miss the sum the most can be read in biology, and a noise ceiling. Then run a deep model on a GPU (for example GEARS on Norman) and score it with the same code, next to the mean and the ridge!!

## A few other things I discovered along the way

- **Perturb-seq / CRISPRa** Single-cell RNA sequencing of cells that each carry a CRISPR perturbation. In Norman et al. one or two genes are switched on (CRISPRa).
- **K562.** It is a leukaemia cell line (chronic myeloid leukaemia)
- **Pretrained gene embeddings (scGPT, Tahoe-x1)** Vectors that describe each gene, learned by a big model on millions of cells. I read them from the weight files and use them as a description of the gene in my ridge, without running the models. First time I was using it.
- **last but not least the Oracle!!** A predictor that copies the closest training perturbation, with a look at the answer, used as an optimistic reference

*The rest of this file below is AI generated*

## The files

The analysis is in notebooks/01_norman_perturbation_baselines.ipynb (Norman et al. 2019, as distributed by scPerturb). The sections that take long to run read tables in results/ or small caches written beforehand by the scripts. The functions are in perturbation_eval/, tests/ holds the unit tests, figures/ the figure of section 6. AI_USAGE.md says what each code file does and how it was made.

## Data

**Not included.** Place the Norman file under data/norman/ next to the repository, the scripts read ../data/ (the file is named NormanWeissman2019_filtered.h5ad). For the scGPT section, download the files best_model.pt and vocab.json of the scGPT whole human checkpoint (about 207 MB, linked in the scGPT repository, MIT licence) into data/scgpt/whole-human/ and run scripts/extract_scgpt_embeddings.py once. For the Tahoe-x1 section, download the 70m-model folder of tahoebio/Tahoe-x1 on Hugging Face (about 284 MB) into data/tahoe-x1/model/, put its vocab.json in data/tahoe-x1/, write data/tahoe-x1/symbol_map.csv (two columns, token for the Ensembl identifier and symbol for the gene symbol, taken from the Norman file, for example with `python -c "import anndata as ad, pandas as pd; v = ad.read_h5ad('data/norman/NormanWeissman2019_filtered.h5ad', backed='r').var; pd.DataFrame({'token': v['ensemble_id'].values, 'symbol': v.index}).to_csv('data/tahoe-x1/symbol_map.csv', index=False)"`) and run scripts/extract_tahoe_embeddings.py --table model.gene_encoder.embedding.weight. The weights are never committed.

**Order to run things.** 1. build_norman_controls.py, 2. run_norman_models.py (two optional arguments, the number of repeats, 4 by default, and the first repeat, 0 by default; each call writes one part) then summarise_norman_models.py, which merges the parts (they write results/models_singles.csv, models_summary.csv and models_learning_curve.csv), 3. build_norman_noise.py, which reads the file by blocks for a number of seconds given as argument (150 by default, for example `python build_norman_noise.py 3600`) and saves its progress, so it is run again until it prints saved, then run_norman_noise.py (they write results/pairs_noise.csv and pairs_noise_null.csv), 4. the two extract_ scripts for sections 6a and 6b (they write data/scgpt/gene_vectors.npz and data/tahoe-x1/gene_vectors.npz). The cache data/norman/effects_cache.npz is written by the first script that needs it.

## Setup

```
pip install -r requirements.txt
pip install -e .
pytest
```

To open the notebook: `pip install jupyterlab`.

## Scripts

| Script | What it does |
|---|---|
| build_norman_controls.py | keeps the control cells of the Norman file |
| build_norman_noise.py, run_norman_noise.py | per perturbation cell counts, sums and variances, then the noise test of the gap between a double and the sum of its singles (idea mine, code made with Claude) |
| run_norman_models.py, summarise_norman_models.py | representations and models for single effects, then merge of the parts |
| norman_data.py | shared paths and loading of the Norman effects (imported by the other scripts) |
| extract_scgpt_embeddings.py, extract_tahoe_embeddings.py | read the pretrained gene vectors (no GPU) |

## Credits

The Norman data come from Norman et al. (Science 365, 786–793, 2019, doi 10.1126/science.aax4438) as distributed by scPerturb (Peidli et al., Nature Methods 2024, doi 10.1038/s41592-023-02144-y; the harmonised files are on Zenodo, doi 10.5281/zenodo.7041849, under a CC BY 4.0 licence). The baseline design follows Ahlmann-Eltze, Huber and Anders (Nature Methods 22, 1657–1661, 2025, doi 10.1038/s41592-025-02772-6). The pretrained gene embeddings come from the scGPT whole human checkpoint of the Bo Wang lab (github.com/bowang-lab/scGPT, MIT licence) and from the 70 million parameter Tahoe-x1 model of Tahoe (huggingface.co/tahoebio/Tahoe-x1, Apache 2.0 licence).

The code of this repository is under the MIT licence (see LICENSE). The data and the pretrained models keep their own licences, given above.
