import numpy as np
from torch import nn, optim
import torch
import math
import torch.nn.functional as F
import argparse
import json
import os # checking cache mechanism

# argument parserinde meqsedi ele budur
# biz gotururuk terminaldan yaziriq ve terminaldan biz deyirik meselen config folderinde filan fayl seklinde olsun
# jsonuda ele ordan gotureceyik
# ona gore de biz bele edirik
parser = argparse.ArgumentParser()

parser.add_argument('--config', type = str)

args = parser.parse_args()


with open(args.config, 'r') as f:
    d = json.load(f) 


# Bunlarin hamisi birbasa bize jsondan gelir
# Model hyperparameters
vocab_size = d.get("vocab_size", 1024)
block_size = d["block_size"]
n_layer = d["n_layer"]
n_head = d["n_head"]
n_embd = d["n_embd"]
dropout = nn.Dropout(d["dropout"])
batch_size = d["batch_size"]

# Training hyperparameters
run_id = d["run_id"]
max_steps = d["max_steps"]
max_lr = d["max_lr"]
warmup_steps = 137
eval_interval = d["eval_interval"]
seed = d["seed"] # seed information for same reproducibility
ablation = d["ablation"]

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"


# Seed 
torch.manual_seed(seed)


# Token embedding and Positional embedding
"""
Pre Layer Norm -> x = x + Attn(Ln1(x))
after x + MLP(LN2(x))





"""

dataset = open('dataset.txt', 'r').read()
#print(f"Dataset length: {len(dataset)} characters")


# Train and validation data split
n = len(dataset)

training = dataset[:int(0.9 * n)]
validation = dataset[int(0.9 * n):]



#region  Byte Pair Encoding Side


# Convert to unicode version 

if os.path.exists('train_ids.pth') and os.path.exists('val_ids.pth') and os.path.exists('merges.pth'):
    train_ids = torch.load('train_ids.pth')
    val_ids = torch.load('val_ids.pth')
    merges = torch.load('merges.pth')

else:
    training_dataset = training.encode('utf-8')
    list_training_dataset = list(training_dataset)


    validation_dataset = validation.encode('utf-8')
    list_validation_dataset = list(validation_dataset)


    # function of bpe
    # bpe ile pairleri sayiriq
    def bpe(list1):
        pairs = {}
        for i,j in zip(list1[:-1], list1[1:]):
            pair = (i,j)
            if pair in pairs:
                pairs[pair] += 1
            else:
                pairs[pair] = 1
        return pairs


    # burda ise onlari sort edirik
    pairs = bpe(list_training_dataset)
    list_merging = pairs
    sorted_pairs = sorted(
        pairs.items(),
        key=lambda item: item[1],
        reverse=True
    )

    #print(sorted_pairs) # biz bunun uzerinden gedeceyik, en cox tekrarlanlari goturecek
    # id-ler 0 dan basladigi ucun bize 1024 e qeder getmeyimiz lazimdir
    # Mende problem bilirsen nedir merging function ile encode function bir birine icine giribdir
    # ona gore problem var
    # biz trainingi edende mecbur oluruq ki digerinide bunun uzerinden etmeye mecbur qaliram
    # buna gore calisib ayirmaq lazimdir
    # sorry problem tapildi
    # bizde merging terefde problem yox imis
    # o zaten oz isini gorurmus bir novu qaydalari oyrenirmis
    # digeri ise yeni encode side ise ondan gelen qaydalari ozune apply edirmis
    # fix! 

    def merging(list1, new_ids, vocab_size):
        merges = {}

        while new_ids < vocab_size:
            pairs = bpe(list1)

            if not pairs:
                break

            sorted_pairs = sorted(
                pairs.items(),
                key=lambda item: item[1],
                reverse=True
            )

            pair = sorted_pairs[0][0]
            merges[pair] = new_ids

            new_list = []
            i = 0

            while i < len(list1):
                if (
                    i + 1 < len(list1)
                    and (list1[i], list1[i + 1]) == pair
                ):
                    new_list.append(new_ids)
                    i += 2
                else:
                    new_list.append(list1[i])
                    i += 1

            list1 = new_list
            new_ids += 1

        return list1, merges


    #print(encoded_list) # get the encoded version

    def encode(list1, merges):

        for pair, new_id in merges.items():

            new_list = []
            i = 0

            while i < len(list1):

                if (
                    i + 1 < len(list1)
                    and (list1[i], list1[i + 1]) == pair
                ):
                    new_list.append(new_id)
                    i += 2
                else:
                    new_list.append(list1[i])
                    i += 1

            list1 = new_list

        return list1


    encoded_training_list, merges = merging(list_training_dataset, 256, vocab_size)

    # Validation ucun elave merge sistemi lazim deyil
    encoded_validation_list = encode(list_validation_dataset, merges)


    def decode(encoded_version, merges):
        list1 = list(encoded_version) # encoded versionu list1 e assign edirik
        reverse_merges = {
            new_id: pair # 256 -> x1,x2 formatindadir
            for pair, new_id in merges.items() # onlari buradan gotururuk
        }

        while any(token in reverse_merges for token in list1): # list1 den her tokeni aldigca reverse_mergesden apaririq
            new_list = [] # new_list gotururuk sonda istifade edeceyik deye

            # ele tokenler varki onlar merge olunmuyub, onlari adi sekilde, pair olanlarin ise kokunu tapiriq ve bitdi
            for token in list1:
                if token in reverse_merges:
                    pair = reverse_merges[token]
                    new_list.extend(pair)
                else:
                    new_list.append(token)

            list1 = new_list

        return bytes(list1).decode("utf-8") # utf-8 dende arxaya qaytarir


    torch.save( torch.tensor(encoded_training_list, dtype = torch.long) , 'train_ids.pth')
    torch.save( torch.tensor(encoded_validation_list, dtype = torch.long) , 'val_ids.pth')
    torch.save(merges, 'merges.pth')
    

# Bu alinan neticeleri save etmek ucundur
# Amma indi bize lazimdir ki onlari load da ede bilek
#print(decoded_version)

#endregion

# token embedding trainable parameterse aiddir
# dataset text -> encoding by bpe algorithm -> token embedding

# Get the tokens
# encoded list uje id seklinde bize catmis versiyadir
tokens = torch.tensor(encoded_list, dtype = torch.long)
x = tokens[:block_size]
sequence_length = x.size(0)



# region Token Embedding
def tokenEmbedding(vocab_size, embedding_size):
    tokenembedding = nn.Embedding(vocab_size, embedding_size) # adi embedding table
    with torch.no_grad():
        tokenembedding.weight.copy_(
            torch.randn(vocab_size, embedding_size) * 0.02
        )
    return tokenembedding


# Token Embedding artiq burda tam sekilde alinibdir, nn embeddingden ve onunla irelileyecik
tokenEmbedding = tokenEmbedding(vocab_size, n_embd)

# endregion


# region Positional Embedding
# Positional Embedding bize gosterir ki, sozler positional olaraq nece yerlesibdir
# Positional encodingde esas odur ki, bizim ucun sequence lengthdeki tokenler
# Yeni meselen salam necesen ile salam neyniyirsen bir birinden cox ferqlenir
# ona gore her bir cut yerde duranlar ucun ayri bir dustur
# tek yerde duranlar ucun ayri bir dustur
# block size ile eliyendede sequence length hissesine qeder gozlemeliyik
# Positinal encoding -> sinusoid ve cosinisoid kimi fix dusturlar uzerinden gede bilerik
# Yada random initialization -> random initialize edirler ve ondan sonra trainable edirler 
# ve onlari dovler erzinde training edirler

# nn.parameter -> parametrin oyrenile bilen oldugunu gosterir bizim ucun
# nn.init -> baslangic qiymetlerini mueyyenlesdirir parametrin
# standard deviation -> 0.02 dir ve bu chebiyev teoremine gore 68 faiz ehtimal demekdir mean de 0 olur


def positionalEmbedding(block_size, embedding_size): # positional embedding
    positionalEmbedding = nn.Embedding(block_size, embedding_size)
    with torch.no_grad(): # torch no grad ozumuz qesden yaziriq, gradienltlerin olacagini bildirmek ucun 
        positionalEmbedding.weight.copy_(
            torch.randn(block_size, embedding_size) * 0.02 # standard sapma
        )
    return positionalEmbedding


positionalEmbedding = positionalEmbedding(block_size, n_embd)

#endregion


# burda pos_emb ve tok_emb teyin elemek lazimdir bax bel, cunki embedding yarandi bes icine ne verirsen
# onuda bilmelisen
pos_emb = positionalEmbedding(torch.arange(sequence_length))
tok_emb = tokenEmbedding(x)
x = tok_emb + pos_emb
x = dropout(x)



# softmax function bizim ucun butun tokenler arasinda ehtimal paylanmasi etmek ucundur
# tokenler arasinda hansinin daha cox ehtimal olacagini gosterir
# p / p.sum() -> normalization ucundur
# yeni bu tokenlerin logitsini alib softmaxdan keciririk ve bu tokenlerin ehtimalini tapiriq

# region
def softmax(x):
    e_x = np.exp(x - np.max(x))
    result = e_x / e_x.sum()
    return result

# endregion

# causal mask geleceyi gormemek, ancag kecmis ile elaqede qalmaq ucun istifade olunur
# burda ise range funksiyasi ile yazmisiq.

# region
def apply_causal_mask(scores):
    T = scores.size(1)
    for i in range(T):
        scores[i, i+1:] = float("-inf")   # i-ci sətirdə i+1-dən sona qədər
    return scores
# endregion




# linear funksiyalarin yaradilmasi
def create_linear(input_size, output_size):
    W = nn.Linear(input_size, output_size, bias = False)
    nn.init.normal_(W.weight, mean = 0.0, std = 0.02)
    return W



# head_size ile n_head multiply olacaq ve olculeri 16 olacaq
# n_head cox olmasinin sebebi ise cumle icinde muxtelif elaqeleri oyrenmesi ile baglidir
# Sual ise niye embedding_size, head_size olmasi ile baglidir
# Embedding size olmasi -> ona gelen tokenlerinde o qeder olculur olacagi ile baglidir, multiply terefi
# Head_size olmasi ise -> axirda her biri concat olunacag multi head attentiona gore ona gore olculeri mueyyenlesdirir.




# Adi self attentionda head_size qurmagina bele ehtoyyac yoxdur!

# Testden bizi isteyirki qkv birlikde one linear seklinde olsun
# sadece istediyi bizden odur ki, biz birlesdirek ve sonra ayiraq
# matrix multiplication azaltmaq ucun
# model birdefelik herseyi hesablamaga calisacaq deye gpu utilization yuksek olacaq


# region Self Attention
def SelfAttention(sequence_length, embedding_size,x):
    # @ -> matrix multiplication
    # softmax -> normalization etmek ucundur
    # cross-entropy -> alinmis softmaxdan -ln(softmax_result) -> loss function kimi istifade olunur
    T = sequence_length
    C = embedding_size
    # bu cumlenin uzunlugu ve ona aid embeddingler ile yeni positional embedding
    sequence_length, embedding_size = x.size()
    # demeli burada x olmalidir -> x-i input kimi gotururler ve buna gorede x tam olaraq inputdur
    # burada sadece T*C formatindadir, token * channel 
    # buradada token vurulsun channel , block size ve embedding size olmalidir

    head_size = embedding_size // n_head 
    # W ler - weightsdir
    # Q,k,v ise sadece bize lazim olan query,key, valuedir yeni neticeler

    # torch randomizasiya ederek bizim ucun lazim olan weightleri verir
    Wqkv = nn.Linear(C, 3*C, bias=False)

    qkv = Wqkv(x)
    q,k,v = qkv.split(C, dim = -1)
    
    # uje q,k,v nin olcusu bizde alinir sequence length * head_size olur
    scores = ( (q @ k.T) / math.sqrt(k.size(1)))
    attention = apply_causal_mask(scores)
    attention = F.softmax(attention,dim = -1) # dimensionaltiy rowlar uzerinde aparilmasini isteyirik
    # her bir rowun normalizasiyasi ele olsun ki cemleri 1 e beraber olsun 

    attention = attention @ v

    return attention

# endregion


# MultiHeadAttention hissesinde ise onlar concat olunacaq
# MultiHead Attentionda eledirki biz onu bezi hisselere ayiracayiq
# Sonra ise hemin hisseleri birlesdireceyik 
# Bundan sebeb bizde C,C seklinde olmalidir
# Funksiyanin icinde yazmaq serf elemeyecek, cunki bizde her loop erzinde, funksiya isleyecek
# Burda problem yoxdur, amma problem odur ki, o andan etibaren herdefe yenisi yaradilir, kohnesi cumulative olmur
# Bu sebebi aradan qaldirmaq ucun initialization muhitini kenarda etmek lazimdir
def MultiHeadAttention(embedding_size, sequence_length,Wqkv,x, Wo,n_head = 4):
    T = sequence_length
    C = embedding_size
    T,C = x.size()
    head_size = embedding_size // n_head # d_k

    heads = []
    qkv = Wqkv(x)
    # Burdada c ile olunur, amma ki eger q heads, k heads ve artiq v heads tapanda onda uje avtomatik olaraq heads size kecirik
    q,k,v = qkv.split(C, dim = -1)    
    q_heads = q.split(head_size, dim=-1)
    k_heads = k.split(head_size, dim=-1)
    v_heads = v.split(head_size, dim=-1)
    for i in range(n_head):
        q = q_heads[i]
        v = v_heads[i]
        k = k_heads[i]
        scores = ( (q @ k.T) / math.sqrt(k.size(1)))
        attention = apply_causal_mask(scores)
        attention = F.softmax(attention, dim = -1)
        attention = dropout(attention)
        attention = attention @ v
        heads.append(attention)


    result = torch.cat(heads, dim=-1)  # Concatenate along the last dimension
    # burda bize birdenede elave olaraq lazimdirki headler duz elaqededir
    # amma Wo olarsa onda uje elave olaraq hemcinin bizde diger headler ile elaqede qurulur
    result = Wo(result) # eger zaten Linear function kimi yaradirsansa bir novu onun icine alirsan
    # son netice olaraq bilirsen ne cixir linear function seklinde: (T,128) @ (128,128) = (T, 128)
    return result


Wqkv = nn.Linear(n_embd, 3*n_embd, bias = False)
nn.init.normal_(Wqkv.weight, mean = 0.0, std = 0.02)
Wo = nn.Linear(n_embd, n_embd, bias = False) # bunu ona gore yaziriq ki butun headler bir biri ile danisa bilsin
nn.init.normal_(Wo.weight, mean = 0.0, std = 0.02)


# gamma ve beta trainable parametrlerdir
# normasllasdirmadan sonra mean = 0 
# variance = 1
# gamma miqyasi deyisir meselen bize 1 ve -1 arasi yoxda 5 min ve -5 min arasi laizmdir
# beta ise onlari shift edir 
# gamma hemcinin bizim dispersiya yayilmasimiza boyudur
# beta ise biz daha cox eded oxu uzerinde menfi veya musbet olan hisselerde ehreketimize baxiriq


# region LayerNorm
def layerNorm(sequence_length, embedding_size, gamma,x, beta, epslon = 3e-4):
    T = sequence_length
    C = embedding_size
    T,C = x.size()
    mean = x.mean(dim=-1, keepdim=True) # dimensionalityni saxlamaq ucun
    variance = ((x - mean) ** 2 ).mean(dim = -1, keepdim = True)

    y = (gamma * ( (x - mean) /  ( (variance + epslon) ** (0.5)) ) + beta)
    return y


gamma = nn.Parameter(torch.ones(n_embd)) # scale etmek ucundur
beta = nn.Parameter(torch.zeros(n_embd)) #shift etmek ucundur

# endregion

# epslon sadece bu asagidaki hisse menfi falan olmasin deye, stabilliyi qoruyur o qeder


# residual connection -> evvelki melumatlari unutmamaq ucun istifade olunan mexanizmdir
# residual connection bize melumatlari multi head attention terefden getirir
# ele bil attention mexanizmini unutmut

def add(x, output):
    return x + output


# Multi Layer perception
# bu hisse hemsinin position-wise feed-forward network adlanir





def MLP(sequence_length, embedding_size,x, W1, W2):
    x = W1(x) # artiq daha boyuk olculu shape icine girdi
    x = F.gelu(x, approximate = 'tanh')
    x = W2(x)
    x = dropout(x)
    return x
    

# Burda w1 and w2 ayri goturulur, cunki onda yeniden butun parameters paylanmir

W1 = nn.Linear(n_embd, 4*n_embd, bias=False)
W2 = nn.Linear(4*n_embd, n_embd, bias=False)

nn.init.normal_(W1.weight, mean=0.0, std=0.02)
nn.init.normal_(W2.weight, mean=0.0, std=0.02)


# bir transformer block -> 
# input -> tokens
# layer Norm
# multihead attention
# Layer norm 2
# MLP + GELU
# Output tokens
# Layer norm olur ve attention mexanizm olur
# +
# Layer norm olur ve mlp mexanizm olur

# layer vasitesi ile biz o blocklari tetbiq edeceyik


# Block mexanizm kimi qururuq
# Burda bele deyek evvelce funksiyalari qururuq, ondan sonra ise onlari block kimi edirik 


# Burda demeli ln1 olan hisse var ha onlar layernormu ifade edir bizim ucun

# esas linear funksiyalarin yaradilmasi
def create_block(C):

    block = {
        "Wqkv": create_linear(C, 3*C), 
        "Wo": create_linear(C, C),
        "W1": create_linear(C, 4*C),
        "W2": create_linear(4*C, C),
        "ln1": nn.LayerNorm(C),
        "ln2": nn.LayerNorm(C)
    }

    return block

def transformer_block(x, block):

    T, C = x.size()



    x = x + MultiHeadAttention(
        C,
        T,
        block["Wqkv"],
        block["ln1"](x),
        block["Wo"],
        n_head
    )


    x = x + MLP(
        T,
        C,
        block["ln2"](x),
        block["W1"],
        block["W2"]
    )

    return x



# eslinde x artiq token halini almis halidir
 
blocks = [] # blocks hazir
for i in range(n_layer):
    blocks.append(create_block(n_embd))


# biz gerek bu forward funksiyasinin icine qoymayaq butun bloklarin yaradilmasini
# bizde birdefe yaranir ve forward ile sadece onlarin icinde dovr etmek prinsipi ile isleyeceyik

# initialization for final layer n
finalLayerGamma = nn.Parameter(torch.ones(n_embd)) # scale etmek ucundur
finalLayerBeta = nn.Parameter(torch.zeros(n_embd)) #shift etmek ucundur


# batch function

def batch(tokens, batch_size, block_size):
    x,y = [], []
    
    indices = torch.randint(0, len(tokens) - block_size, (batch_size,)) # burdan batch size qeder secilecek
    for i in indices:
        x.append(tokens[i: i+block_size])
        y.append(tokens[i+1 : i+1+block_size]) # target inputdan +1 sonra olmalidir
    x = torch.stack(x)
    y = torch.stack(y)
    return x,y







# forward function
def forward(tokens):

    sequence_length = tokens.size(0)
    tok_emb = tokenEmbedding(tokens) 
    pos_emb = positionalEmbedding(torch.arange(sequence_length)) # biz burda idleri  vermeliyik ona gore bele yazmaliyiq
    x = tok_emb + pos_emb # Token Embedding side okay
    x = dropout(x)
    for i in range(n_layer): # burda ise bizim ucun artiq transformer arxitekturasinda islemeler baslayit
        x = transformer_block(x, blocks[i])
    finalLayerNorm = layerNorm(
            sequence_length=x.size(0),
            embedding_size=n_embd,
            gamma=finalLayerGamma,
            x=x,
            beta=finalLayerBeta,
            epslon=3e-4
    )
    x = finalLayerNorm # burda bu funksiya kimi bize qaytarmir, avtomatik olaraq bir deyer qaytardigi ucun bele yazmaliyiq
    
    return x # x deyiseninin qiymetini almaq
    

    
# mentiq eslinde cox sadedir
# tokenler oz yerlerini alir, transformer blokunun icine girib training olunur, sonra ise ehtimallari en yuksek olanlar
# secilirler
    
    
# Language Model Head lazimdir artiq
# forward-dan aldigimiz x tensorununun shapeni vocaba uygun sekilde cevireceyik
result = forward(tokens[:block_size]) # burda yeni hamisini cagirma demek isteyir

logits = result @ tokenEmbedding.weight.T  # burda result transformerden cixmis tokenler
# o biri ise bizim matriximizdir
# yeni bir novu biz artiq oyretmisik bele deyek 

print(logits)



# region Cross Entropy
# Cross Entropy Loss
# Biz axirda logitsleri hesablayiriq ve hemin logitslerden artiq softmax tetbiq ederek ehtimallari secirik
# Softmax tetbiq olanda model bizde sehv sozleride sece biler
# Amma zaten biz x, y yeni input -> target mentiqi ile verdiyimiz ucun
# Model axirda duzgun versiyasini oyrenmeye tesviq olunur



# Convert to Random Window Sampling

def CrossEntropy(tokens):
    # random bir reqem tapmaq ucun istifade olunur
    # burda biz gotururuk (1024-128) = 896 0 -> 895 arasinda birdene sey sececek
    
    i = torch.randint(0, len(tokens) - block_size, (1,)).item()
    X = tokens[i:i+block_size] # input
    y = tokens[i+1:i+block_size+1] # target

    forward_function_result = forward(X) # biz X uzerinden training edirik 
    logits = forward_function_result @ tokenEmbedding.weight.T # biz logitsler uzerinden apaririq ehtimallari
    forward_function_result = F.softmax(logits, dim = -1) # row-lar uzerinden getmek
    selected_probs = []
    for i in range(len(y)):
        probability = forward_function_result[i, y[i]]
        selected_probs.append(probability)
    selected_probs = torch.stack(selected_probs)
    loss = -torch.log(selected_probs)
    loss = loss.mean()

    return loss

crossEntropyLoss = CrossEntropy(tokens)
print(crossEntropyLoss)

# eger model training olunmayibsa initialization halinda biz 1 / vocab_size olmasini gozleyirik
# log ile amma

#endregion