1. Overview
1.1 The four parts
This assignment has four independent parts, one for each topic of this module. Each part has
its own dataset and its own model, and the four meet in one web app at the end.
Part Topic What you build Data
A Masked
autoencoder

Pretrain a small vision transformer on satellite
images without labels, then recognise land cover
from only 16 labelled images per class

EuroSAT

B Variational
autoencoder

Reconstruct, sample and morph handwritten
Urdu characters

UHaT

C Diffusion (DDPM) Write a requested Urdu character in new

handwriting, from pure noise

UHaT

D Retrieval-
augmented

generation

Answer biomedical research questions from
PubMed abstracts, with sources, and measure
how well retrieval works

BioASQ

Each part follows the lecture slides: MAE (75% masking, asymmetric encoder–decoder, loss on
masked patches), VAE (ELBO, reparameterisation, closed-form KL), DDPM (forward process,
Lsimple, training and sampling algorithms) and RAG (bi-encoder retrieval, top-k, prompt with
retrieved context, generator).
1.2 What you write and what you are given
Part You write You may use ready-made

A patch embedding, positional embeddings, ran-
dom masking, encoder and decoder assembly,

the masked loss, the linear classifier

nn.TransformerEncoderLayer
as a building block

B encoder, decoder, reparameterisation, the
ELBO loss, sampling and interpolation

–
C noise schedule, forward noising, the Lsimple
training loop, the sampling loop

the U-Net architecture
(diffusers.UNet2DModel,
random initialisation)

D chunking, mean pooling, the embedding index,
top-k search, the prompt, the retrieval metrics

a pretrained sentence encoder
and a pretrained small language
model

The starter code in the Appendix loads and preprocesses all three datasets. Everything after
loading is your work.

3

1.3 Datasets
Dataset Content Licence
EuroSAT RGB 27,000 Sentinel-2 satellite tiles, 64 × 64 colour,
10 land-cover classes; splits 16.2k / 5.4k / 5.4k

see dataset page

UHaT handwritten Urdu characters and digits from

more than 900 writers, 28 × 28 grayscale, sepa-
rate train and test folders; we use the 40 char-
acter classes only

CC BY 4.0

BioASQ (mini) 40.2k PubMed research abstracts, and biomed-
ical questions written by experts, each with a

reference answer and the ids of the abstracts
that answer it; the test split has 707 questions

CC BY 2.5

EuroSAT https://huggingface.co/datasets/blanchon/EuroSAT_RGB (down-
loads automatically)

UHaT https://zenodo.org/records/3670611 (data.zip, 32.9 MB), or
the Kaggle copy https://www.kaggle.com/datasets/hazrat/
uhat-urdu-handwritten-text-dataset

BioASQ https://huggingface.co/datasets/enelpol/rag-mini-bioasq

(downloads automatically)

Medical content

Part D works with real biomedical research abstracts. Your app answers research ques-
tions for learning purposes only and must show this notice next to every answer: “For

educational use only. Not medical advice.”

2. Instructions
The four parts are independent: do them in any order. Every deliverable must be in your
GitHub repository.
Allowed and forbidden
Allowed: torch (including nn.TransformerEncoderLayer and
nn.TransformerEncoder for Part A), diffusers.UNet2DModel (Part C only),
transformers (AutoTokenizer, AutoModel, AutoModelForCausalLM, generate,
apply chat template, for Part D only), datasets, numpy, matplotlib, rouge-score,
the starter code, and any front-end framework.
Forbidden anywhere in your code: pretrained weights of any kind in Parts A–C,
timm, the transformers ViT/ViTMAE classes, every diffusers scheduler and pipeline
(DDPMScheduler, DDPMPipeline, . . . ), diffusers autoencoders,
sentence-transformers, LangChain, LlamaIndex, FAISS, Chroma or any other vector
database, and scikit-learn.
2.1 Task 0 – Run the starter code
0.1 Set up the folders as in Appendix A.2 and run check starter.py.
0.2 Report every printed shape and count, and include the two example grids it saves.

4

2.2 Part A – Masked autoencoder on satellite images
Each 64 × 64 image is cut into 8 × 8 patches: 64 patches of 8 · 8 · 3 = 192 numbers (patchify
in the starter code).
Use exactly this architecture:
Patch embedding nn.Linear(192, 192)
Positional embedding learned, one 192-dimensional vector per patch position,

added to every patch

Masking 75%: keep 16 random patches per image, a new random

choice for every image and every step

Encoder 6 nn.TransformerEncoderLayers, width 192, 3 heads,
feed-forward 768, sees the 16 visible patches only, followed
by LayerNorm

Decoder nn.Linear(192, 128), then a learned mask token placed
at every masked position, a learned 128-dimensional
positional embedding, 2 nn.TransformerEncoderLayers

(width 128, 4 heads), and nn.Linear(128, 192) predict-
ing the pixels of every patch

Loss mean squared error on the masked patches only
A.1 Pretrain on the 16.2k training images, ignoring their labels: AdamW, learning rate
5 × 10−4
, weight decay 0.05, batch size 256, 100 epochs. Log the loss per epoch.
A.2 Reconstructions. For 8 test images, show three rows: the masked input (masked patches
grey), the reconstruction (predicted masked patches pasted into the visible ones), and the
original.
A.3 Few-label classifier. Freeze the encoder. For an image, feed all 64 patches (no masking)
and average the encoder outputs into one 192-dimensional feature. Train nn.Linear(192,
10) with cross-entropy on the 160 images chosen by few label indices (16 per class):
AdamW, learning rate 10−3

, 200 epochs, all 160 images in one batch.
A.4 Report test accuracy on the 5.4k test images and the 10 × 10 confusion matrix.
2.3 Part B – Variational autoencoder on Urdu handwriting
Use the 40 character classes of UHaT, pixels in [0, 1], white strokes on black (as returned by
the starter code). Labels are not used in this part.
Use exactly this architecture (latent dimension d = 16):
Encoder qφ(z | x) Conv2d(1, 32, 4, stride 2, padding 1), ReLU,
Conv2d(32, 64, 4, 2, 1), ReLU, flatten (64 · 7 · 7), then
two linear layers giving μ and log σ
2
, each of size 16

Decoder pθ(x | z) Linear(16, 64·7·7), reshape, ConvTranspose2d(64, 32, 4,
2, 1), ReLU, ConvTranspose2d(32, 1, 4, 2, 1): one logit
per pixel (Bernoulli decoder)

B.1 Reparameterisation: z = μ + σ ⊙ ε, with ε ∼ N (0, I) and σ = exp( 1
2
log σ
2
).

5

B.2 Loss: the negative ELBO, averaged over the batch:
L(θ, φ; x) = − log pθ(x | z)
| {z }

binary cross-entropy, summed over the 784 pixels
+ −
1
2
X
d
j=1
1 + log σ
2
j − μ
2
j − σ
2
j

| {z }
DKL(qφ(z|x) ∥ N (0,I))
.

B.3 Train with Adam, learning rate 10−3

, batch size 128, 30 epochs. Log the reconstruction

term, the KL term and their sum per epoch, for train and test.
B.4 Show: (a) 16 test images and their reconstructions; (b) 64 new characters decoded from
z ∼ N (0, I); (c) an interpolation: take μ of two test images of different characters and
decode 10 equally spaced points on the line between them.
2.4 Part C – Diffusion: writing a requested character
Same 40 UHaT character classes, pixels rescaled to [−1, 1]. The model is told which character
to write through its class label.
U-Net (architecture only, random initialisation; use exactly this constructor):
1 from diffusers import UNet2DModel
2 unet = UNet2DModel (
3 sample_size =28 , in_channels =1 , out_channels =1 , layers_per_block

=2 ,

4 block_out_channels =(32 , 64 , 128) ,
5 down_block_types =(" DownBlock2D ", " AttnDownBlock2D ", "

AttnDownBlock2D ") ,

6 up_block_types =(" AttnUpBlock2D ", " AttnUpBlock2D ", " UpBlock2D ") ,
7 num_class_embeds =40)
8 # predicted noise : unet (x_t , t, class_labels =y). sample
C.1 Noise schedule: T = 1000, βt

linear from 10−4

to 0.02, αt = 1 − βt
,  ̄αt =
Qt
s=1 αs.

C.2 Forward process in closed form: xt =
√
α ̄t x0 +
√
1 − α ̄t ε, ε ∼ N (0, I). Show one

training image at t ∈ {0, 100, 250, 500, 750, 999}.
C.3 Training (DDPM Algorithm 1): sample x0 and its label y, t ∼ Uniform{1, . . . , T} and ε;
minimise

Lsimple =
ε − εθ
√
α ̄t x0 +
√
1 − α ̄t ε, t, y
2
.

Adam, learning rate 2 × 10−4

, batch size 128, 40 epochs. Log the loss per epoch.
C.4 Sampling (DDPM Algorithm 2): start from xT ∼ N (0, I) and for t = T, . . . , 1:

xt−1 =
1
√
αt

xt −
1 − αt
√
1 − α ̄t
εθ(xt
, t, y)

+ σtz, z ∼ N (0, I), σ2
t = βt
,

with z = 0 at the last step. Clip the result to [−1, 1].
C.5 Show: 8 samples for each of the 40 characters (a 40 × 8 grid, character name on each
row), and the denoising of one sample at t ∈ {999, 750, 500, 250, 100, 0}.

6

2.5 Part D – RAG for biomedical research questions
Pretrained models (fixed for every group):

Retriever (encodes ques-
tions and chunks)

sentence-transformers/
all-MiniLM-L6-v2

384 dimensions
Generator Qwen/Qwen2.5-1.5B-Instruct float16 on the GPU
Load both with transformers (AutoTokenizer, AutoModel, AutoModelForCausalLM); do not
use the sentence-transformers library.
D.1 Chunking. Split every abstract into chunks of at most 150 words with a 30-word overlap
(consecutive chunks share 30 words). Every chunk remembers the id of its abstract.
Report the number of chunks.

D.2 Embedding. Encode every chunk with MiniLM (truncate at 256 tokens). Mean pool-
ing: average the last hidden states over the real tokens, using the attention mask so that

padding is ignored. Then L2-normalise. Save the matrix of chunk embeddings to disk;
this is your index. Questions are encoded the same way.
D.3 Search. With normalised vectors, cosine similarity is a dot product, so the scores of
one question against all chunks are one matrix multiplication. An abstract’s score is the
highest score of its chunks. Return the top-k abstracts.
D.4 Measure retrieval on all test questions with the metrics of Section 3 for k ∈ {1, 5, 10},
and plot Recall@k for k = 1, . . . , 20.
D.5 Generation. For a question, take the top 5 chunks (not whole abstracts), number them
[1]–[5], and build a prompt that tells the model to answer only from these passages, to
cite passage numbers in square brackets, and to say it does not know if the passages do
not contain the answer. Use the model’s chat template, greedy decoding, at most 256 new
tokens.
D.6 Generate answers for the first 100 test questions and evaluate them as in Section 3.
2.6 Analysis
Answer in the blog and in results/analysis.md:
E.1 MAE: why does the MAE mask 75% of an image, when BERT masks only 15% of a
sentence? Use your reconstructions to explain what the model had to learn.
E.2 MAE: the classifier saw only 160 labelled images. Which classes are confused most often,
and why might those land-cover types look alike?
E.3 VAE: how did the reconstruction and KL terms change during training? What would
happen to samples from N (0, I) if the KL term were removed? Reason about it; do not
run it.
E.4 VAE vs. diffusion: compare your VAE samples (Part B) with your diffusion samples
(Part C). Which are sharper, and why? Use the lecture’s comparison of the two objectives.
E.5 Diffusion: which characters does the model write worst, and do they look like other
characters?

7

E.6 RAG: for which questions did retrieval fail (no relevant abstract in the top 10)? Show
three and explain why the retriever missed them. Did the generator still answer, and was
the answer supported by the passages?
E.7 RAG: why is Recall@k lower than Hit@k for the same k?
2.7 Front end and communication
F.1 One web app (Streamlit, Gradio, Flask, . . . ) with four tabs, all running your trained
models:
 MAE: pick a test tile; show masked input, reconstruction, and predicted land-cover
class.
 VAE: a button for new random characters, and a slider that interpolates between
two chosen characters.
 Diffusion: pick a character; generate 8 new samples.
 RAG: type a question; show the answer, the cited passages with their abstract ids,
and the medical notice.
Screenshots of all four tabs in the README.
F.2 Medium blog (1000–2000 words) covering all four parts, with at least one figure per
part.
F.3 LinkedIn post linking the blog and repository.
F.4 GitHub repository: public, reproducible README, meaningful commits from both
members. Upload trained weights to Hugging Face or Google Drive and link them; do not
commit them.
2.8 Required repository layout
starter/ the given files, unchanged
part a mae/ model, pretraining, reconstructions, few-label classifier
part b vae/ model, training, reconstructions, samples, interpolation
part c diffusion/ schedule, training, sampling
part d rag/ chunking, index, search, retrieval metrics, generation, evaluation
results/ figures, tables, rag answers.jsonl, human eval.csv, analysis.md
app/ front end
README.md how to run everything, links to weights
3. Evaluation
3.1 Part A – MAE
Test accuracy of the few-label classifier, 1
m
P
i
1[ˆy
(i) = y
(i)
], over the 5.4k test images, and the

confusion matrix. Chance is 10%.
3.2 Part B – VAE
The mean negative ELBO on the test images, split into its reconstruction and KL terms, in
nats per image. Lower is better.

8

3.3 Part C – Diffusion
Blind recognisability test. Generate one sample of each of the 40 characters and shuffle
them. Each member independently writes down which character each image shows, without
seeing the labels. Report the share each member got right, and the share of images where both
members agreed. Save the sheet as results/human eval.csv.
3.4 Part D – Retrieval
For a test question q let Rq be its set of relevant abstract ids (from relevant ids) and topk
(q)

the k abstracts your retriever returns. Average over all test questions:
Hit@k 1

|topk
(q) ∩ Rq| ≥ 1

: at least one relevant abstract was found

Recall@k
|topk
(q) ∩ Rq|
min(k, |Rq|)

: the share of the relevant abstracts found, out of as

many as could fit in k; a perfect retriever scores 1

MRR@10 1

rank of the first relevant abstract if it is in the top 10, otherwise 0
For reference: with 40,000 abstracts, a retriever that picks at random has Hit@10 of about
0.025% for a question with one relevant abstract.
3.5 Part D – Generation
On the first 100 test questions:
ROUGE-L F-measure between the generated answer and the reference answer

(rouge-score package)

Citation precision of all passage numbers cited in the answers, the share that point

to a chunk whose abstract is in Rq

“I don’t know” rate share of answers where the model said the passages do not contain

the answer

In addition, both members read 20 of these answers (fixed seed) with their retrieved passages
and mark each one: supported (everything it says is in the passages) and correct (agrees with
the reference answer). Add these columns to results/human eval.csv.
What to expect

MAE reconstructions are blurry but keep the layout of fields, roads and water; the few-
label classifier should be far above the 10% chance level. VAE samples are recognisable

but blurry; DDPM samples are sharper. For retrieval, Hit@10 should be far above the
random level; if it is close to zero, check that you normalised the embeddings and used
the attention mask in the pooling. If Recall@k is above 1, your denominator is wrong.
3.6 Correctness checks
Include the output of these checks in your README.
 MAE: exactly 48 of 64 patches are masked in every image, and the loss is computed only
on them.
 VAE: the KL term is never negative, and equals 0 when μ = 0 and log σ
2 = 0.

 DDPM: α ̄T is close to 0 (about 4 × 10−5

), so xT is almost pure noise; and the noised

image at t = 999 looks like noise.
9

 RAG: every chunk has at most 150 words; the norm of every embedding is 1; with the
relevant ids placed first in the ranking (a perfect retriever), your metric code returns
Hit@k = Recall@k = MRR@10 = 1.
4. Results
Present the following in results/ and in the blog, using these layouts.
4.1 Table 1 – Data

EuroSAT train / test images; labelled images used
UHaT character classes; train / test images
BioASQ abstracts; chunks; test questions
Mean number of relevant abstracts per test question

4.2 Table 2 – Training
Model Parameters Final training loss Time / GPU
MAE (encoder + decoder)
VAE
DDPM U-Net
4.3 Table 3 – Image results

MAE few-label classifier: test accuracy
VAE: test negative ELBO = reconstruction + KL (nats)
Diffusion: blind test, member 1 / member 2 correct (of 40)
Diffusion: images where both members agreed (of 40)

4.4 Table 4 – Retrieval
Hit@1 Hit@5 Hit@10 Recall@1 Recall@5 Recall@10 MRR@10

4.5 Table 5 – Generation (100 questions)

ROUGE-L
Citation precision
“I don’t know” rate
Human: supported, member 1 / member 2 (of 20)
Human: correct, member 1 / member 2 (of 20)

4.6 Figures
1. MAE: pretraining loss; masked input / reconstruction / original grid; confusion matrix.
2. VAE: loss terms per epoch; reconstructions; 64 samples; interpolation.
3. Diffusion: forward noising of one image; 40 × 8 sample grid; denoising of one sample.

10

4. RAG: Recall@k for k = 1, . . . , 20.
5. Screenshots of the four app tabs.
4.7 Qualitative samples
In results/samples.md and the blog: five RAG questions with the answer, the cited passages
and the reference answer, including at least one where retrieval failed and one where the model
said it did not know.

11

Appendix: Starter Code
The starter code loads and preprocesses the three datasets. Put all files in a folder called
starter/ and run them from there.
A.1 Environment
1 pip install torch transformers datasets diffusers rouge - score
matplotlib pillow
A.2 Getting the data
EuroSAT and BioASQ download automatically from Hugging Face the first time they
are loaded. For UHaT, download data.zip from Zenodo (or Kaggle) and unzip it into
starter/data/uhat/. The loader finds the characters train and test folders by their names,
whatever the exact path inside the zip.
A.3 eurosat.py – Part A
1 """ Part A data : EuroSAT RGB satellite tiles (64 x 64 , 10 land - cover
classes )."""
2 import numpy as np
3 import torch
4 from datasets import load_dataset
5
6 EUROSAT_REPO = " blanchon / EuroSAT_RGB "
7 CLASS_NAMES = [" AnnualCrop ", " Forest ", " HerbaceousVegetation ", "
Highway ", " Industrial ",
8 " Pasture ", " PermanentCrop ", " Residential ", " River ", "

SeaLake "]

9 PATCH = 8 # 64 / 8 = 8 x 8 = 64
patches per image
10
11 def load_eurosat_split ( split ) :
12 """ split in { ’ train ’, ’validation ’, ’test ’}.
13 Returns images (N, 3 , 64 , 64) float32 in [0 , 1] and labels (N ,)

int64 ."""

14 ds = load_dataset ( EUROSAT_REPO , split = split )
15 imgs = np . stack ([ np . asarray ( im . convert ("RGB ") , dtype = np . uint8 )

for im in ds [" image "]])

16 images = torch . from_numpy ( imgs ) . permute (0 , 3 , 1 , 2) . float () /

255.0

17 labels = torch . tensor ( ds [" label "] , dtype = torch . long )
18 return images , labels
19
20 def few_label_indices ( labels , per_class =16 , seed =42) :
21 """ Indices of a fixed labelled subset : ‘per_class ‘ images of each

class .

22 Every group gets the same 160 images ."""
23 rng = np . random . default_rng ( seed )
24 idx = []
25 for c in range (len( CLASS_NAMES ) ) :
26 members = np . flatnonzero ( labels . numpy () == c )
27 idx . extend ( rng . choice ( members , size = per_class , replace = False )

. tolist () )

28 return torch . tensor ( sorted ( idx ) )
29

12

30 def patchify ( images , p = PATCH ) :
31 """(N, C, H, W) -> (N, L, p*p*C) with L = (H/p)*(W/p), patches in

row - major order ."""
32 N , C , H , W = images . shape
33 x = images . reshape (N , C , H // p , p , W // p , p )
34 x = x . permute (0 , 2 , 4 , 3 , 5 , 1) # N, H/p, W/p,

p, p, C

35 return x . reshape (N , ( H // p ) * ( W // p ) , p * p * C )
36
37 def unpatchify ( patches , p = PATCH , C =3) :
38 """ Inverse of patchify : (N, L, p*p*C) -> (N, C, H, W)."""
39 N , L , _ = patches . shape
40 h = w = int( L ** 0.5)
41 x = patches . reshape (N , h , w , p , p , C ) . permute (0 , 5 , 1 , 3 , 2 , 4)
42 return x . reshape (N , C , h * p , w * p )
A.4 uhat.py – Parts B and C
1 """ Parts B and C data : UHaT handwritten Urdu characters (28 x 28 ,
grayscale ).
2 Unzip data .zip from Zenodo (or the Kaggle copy ) into data / uhat / first
."""
3 from pathlib import Path
4 import numpy as np
5 import torch
6 from PIL import Image
7
8 IMG_EXT = {".png ", ".jpg ", ". jpeg ", ".bmp ", ".tif", ". tiff "}
9
10 def _find_split_dir ( root , kind , split ) :
11 """ Find the folder whose name mentions both ‘kind ‘ ( ’ char ’/ ’ digit

’) and

12 ‘split ‘ ( ’ train ’/ ’ test ’) and that contains one sub - folder per

class ."""

13 for d in sorted ( Path ( root ) . rglob ("*") ) :
14 name = d . name . lower ()
15 if d . is_dir () and kind in name and split in name :
16 if any( c . is_dir () for c in d . iterdir () ) :
17 return d
18 found = [str( d ) for d in Path ( root ) . rglob ("*") if d . is_dir ()

][:20]

19 raise FileNotFoundError ( f"No ’{ kind } ’/ ’{ split } ’ folder under {

root }. Folders seen : { found }")

20
21 def load_uhat_characters ( root =" data / uhat ", split =" train ", class_names
= None ) :
22 """ Returns images (N, 1 , 28 , 28) float32 in [0 , 1] with WHITE

strokes on a

23 BLACK background , labels (N ,) int64 , and the list of class names .
24 Pass the training class_names when loading ’test ’ so labels match

."""

25 split_dir = _find_split_dir ( root , " char ", split )
26 if class_names is None :
27 class_names = sorted ( c . name . lower () for c in split_dir .

iterdir () if c . is_dir () )

28 index = { name : i for i , name in enumerate ( class_names ) }
29 images , labels = [] , []
30 for cdir in sorted ( split_dir . iterdir () ) :

13

31 if not cdir . is_dir () or cdir . name . lower () not in index :
32 continue
33 for f in sorted ( cdir . iterdir () ) :
34 if f . suffix . lower () in IMG_EXT :
35 im = Image . open ( f ) . convert ("L") . resize ((28 , 28) )
36 images . append ( np . asarray ( im , dtype = np . float32 ) /

255.0)

37 labels . append ( index [ cdir . name . lower () ])
38 x = torch . from_numpy ( np . stack ( images ) ) . unsqueeze (1)
39 # Make polarity consistent : if most pixels are bright , the

background is

40 # white , so invert to get white strokes on black .
41 flip = x . mean ( dim =(1 , 2 , 3) ) > 0.5
42 x [ flip ] = 1.0 - x [ flip ]
43 return x , torch . tensor ( labels , dtype = torch . long ) , class_names

A.5 bioasq.py – Part D
1 """ Part D data : biomedical questions + PubMed abstracts (BioASQ , mini
version )."""
2 from datasets import load_dataset
3
4 BIOASQ_REPO = " enelpol /rag -mini - bioasq "
5
6 def load_corpus () :
7 """ Returns { passage_id (int): passage text (str)} for all 40k

abstracts ."""

8 ds = load_dataset ( BIOASQ_REPO , "text - corpus ")
9 split = list ( ds . keys () ) [0] # the corpus has

a single split

10 return {int ( r ["id"]) : r [" passage "] for r in ds [ split ] if r ["

passage "]}

11
12 def load_questions ( split =" test ", corpus = None ) :
13 """ Returns a list of dicts : {qid , question , answer , relevant_ids

}.

14 relevant_ids = the ids of the abstracts that answer the question

(the

15 ground truth for measuring retrieval ). If ‘corpus ‘ is given , ids

that are

16 not in the corpus are dropped , and questions left with none are

skipped ."""

17 ds = load_dataset ( BIOASQ_REPO , " question -answer - passages ", split =

split )
18 out = []
19 for r in ds :
20 rel = [int( i ) for i in r [" relevant_passage_ids "]]
21 if corpus is not None :
22 rel = [ i for i in rel if i in corpus ]
23 if rel :
24 out . append ({"qid": int( r ["id"]) , " question ": r [" question "

] ,

25 " answer ": r [" answer "] , " relevant_ids ": rel })
26 return out

A.6 viz.py – image grids

14

1 import matplotlib
2 matplotlib . use ("Agg")
3 import matplotlib . pyplot as plt
4 import torch
5
6 def save_grid ( images , path , nrow =8 , titles = None ) :
7 """ images : (N, C, H, W) in [0 , 1]. Saves an nrow - wide grid to ‘

path ‘. """

8 images = images . detach () . cpu () . clamp (0 , 1)
9 n = images . shape [0]
10 rows = ( n + nrow - 1) // nrow
11 fig , axes = plt . subplots ( rows , nrow , figsize =(1.4 * nrow , 1.4 *

rows ) , squeeze = False )

12 for i , ax in enumerate ( axes . flat ) :
13 ax . axis ("off ")
14 if i < n :
15 img = images [ i ]. permute (1 , 2 , 0) . numpy ()
16 ax . imshow ( img . squeeze ( -1) if img . shape [ -1] == 1 else img ,

cmap =" gray ", vmin =0 , vmax =1)

17 if titles is not None :
18 ax . set_title ( titles [ i ] , fontsize =7)
19 fig . tight_layout ()
20 fig . savefig ( path , dpi =120)
21 plt . close ( fig )

A.7 check starter.py – where your code begins
1 import os
2 import torch
3 from viz import save_grid
4 from eurosat import load_eurosat_split , few_label_indices , patchify ,
unpatchify , CLASS_NAMES
5 from uhat import load_uhat_characters
6 from bioasq import load_corpus , load_questions
7
8 os . makedirs (" results ", exist_ok = True )
9
10 # ---- Part A: EuroSAT ----
11 x_tr , y_tr = load_eurosat_split (" train ")
12 x_te , y_te = load_eurosat_split (" test ")
13 few = few_label_indices ( y_tr )
14 p = patchify ( x_tr [:8])
15 print (" EuroSAT train ", tuple ( x_tr . shape ) , " test ", tuple ( x_te . shape ) )
16 print ("few - label subset :", len( few ) , " images ; patches per image :",
tuple ( p . shape ) )
17 assert torch . equal ( unpatchify ( p ) , x_tr [:8])
18 save_grid ( x_tr [:32] , " results / eurosat_examples .png", nrow =8 ,
19 titles =[ CLASS_NAMES [ i ] for i in y_tr [:32]])
20
21 # ---- Parts B and C: UHaT characters ----
22 c_tr , l_tr , names = load_uhat_characters ( split =" train ")
23 c_te , l_te , _ = load_uhat_characters ( split =" test ", class_names = names )
24 print (" UHaT train ", tuple ( c_tr . shape ) , " test ", tuple ( c_te . shape ) , "
classes :", len ( names ) )
25 print (" class names :", names )
26 pick = torch . randperm (len ( c_tr ) ) [:64]

15

27 save_grid ( c_tr [ pick ] , " results / uhat_examples .png", nrow =8 , titles =[
names [ i ] for i in l_tr [ pick ]])
28
29 # ---- Part D: BioASQ ----
30 corpus = load_corpus ()
31 qs = load_questions (" test ", corpus )
32 print (" BioASQ corpus :", len( corpus ) , " abstracts ; test questions :",
len ( qs ) )
33 print (" example :", qs [0][ " question "] , "| relevant ids:", qs [0][ "
relevant_ids " ][:5])