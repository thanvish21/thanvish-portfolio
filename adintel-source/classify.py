# DecisionHead from IamBusy/OpenJev v0.3.2, src/openjev/model.py, Apache 2.0.
# AdIntel adapts the historical v0.1 head with custom ad training and ONNX embeddings.
import math,json,torch,numpy as np,onnxruntime as ort
from torch import nn
from tokenizers import Tokenizer
torch.set_num_threads(2)
torch.manual_seed(17)
class DecisionHead(nn.Module):
    def __init__(self, dim, hidden_dim=128, dropout=0.1, base_scale=20.0):
        super().__init__()
        self.type_embedding = nn.Embedding(3, 8)
        self.residual = nn.Sequential(
            nn.Linear(dim * 4 + 8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.log_scale = nn.Parameter(torch.full((3,), math.log(base_scale)))

    def forward(self, query, options, mask, types, baseline=False):
        cosine = torch.einsum("bd,bkd->bk", query, options)
        if baseline:
            score = cosine * 20.0
        else:
            q = query[:, None, :].expand_as(options)
            type_features = self.type_embedding(types)[:, None, :].expand(-1, options.shape[1], -1)
            features = torch.cat(
                (q, options, torch.abs(q - options), q * options, type_features), dim=-1
            )
            score = cosine * self.log_scale[types].clamp(-2, 5).exp()[:, None]
            score = score + self.residual(features).squeeze(-1)
        return score.masked_fill(~mask, -1e9)

tok=Tokenizer.from_file('model/tokenizer.json')
tok.enable_padding()
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
session=ort.InferenceSession('model/model.onnx',opts)
def enc(txt):
 allx=[]
 for i in range(0,len(txt),32):
  batch=tok.encode_batch(txt[i:i+32])
  data={k:np.array([getattr(t,v) for t in batch],dtype=np.int64) for k,v in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
  x=session.run(None,data)[0]
  x=(x*data['attention_mask'][:,:,None]).sum(1)
  allx.append(x/np.linalg.norm(x,axis=1,keepdims=True))
 return torch.tensor(np.vstack(allx),dtype=torch.float32)
labels=[['Static image','Video','Carousel','Testimonial'],['Question','Pain point','Promise','Curiosity'],['Free workshop','Free guide','Course','Trial'],['Awareness','Consideration','Conversion','Retention']]
signals=[['One still poster with headline','Short moving footage with a play button','Swipe through a series of slides','A personal customer quote and portrait'],['Starts with a direct question','Calls out a frustrating problem','Promises a tangible outcome','Teases a surprising secret'],['Register for a free online workshop','Download a free PDF guide','Enroll in a paid class','Try it free for seven days'],['Discover the brand for the first time','Compare features and see the demo','Buy now and sign up today','Existing members return and renew']]
dims=['creative format','opening hook','offer','funnel stage']
queries=[]; options=[]; y=[]
for a,b,d in zip(labels,signals,dims):
 for j in range(4):
  for prompt in [a[j],b[j],a[j]+' '+b[j],b[j]+' in a new campaign']:
   queries.append('Identify the '+d+'\n'+prompt)
   options.append([t+' '+v for t,v in zip(a,b)])
   y.append(j)
n=len(y)
for i in range(72):
 for k in range(4):
  j=[(i*7+i//5)%4,(i//2+i//9)%4,(i//3+i//7)%4,(i//4+i//11)%4][k]
  queries.append('Identify the '+dims[k]+'\n'+signals[k][j]+' for '+['design','AI','marketing','technology','business','career'][i//12])
  options.append(options[k*16])
q=enc(queries)
unique=sum([options[k*16] for k in range(4)],[])
o=enc(unique).reshape(4,4,-1)[[i//16 if i<n else (i-n)%4 for i in range(len(q))]]
m=DecisionHead(384)
optimizer=torch.optim.AdamW(m.parameters(),lr=.002)
def run(l):
 return m(q[:l],o[:l],torch.ones(l,4,dtype=torch.bool),torch.zeros(l,dtype=torch.long))
for _ in range(20):
 loss=nn.functional.cross_entropy(run(n),torch.tensor(y))
 optimizer.zero_grad();loss.backward();optimizer.step()
m.eval()
with torch.no_grad():
 probs=run(len(q))[n:].softmax(-1).reshape(72,4,4)
 results=[[[int(p.argmax()),round(float(p.max()),5)] for p in row] for row in probs]
 json.dump(dict(labels=labels,signals=signals,results=results),open('decisions.json','w'))
 print(probs.argmax(-1).bincount() if False else probs.argmax(-1).T)
