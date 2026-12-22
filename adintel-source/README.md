# AdIntel interactive replay
 
I remade the AdIntel demo Vaibhav Sisinty showed. This independent project explores how a decision model can organize ads by format, hook, offer and funnel stage.

[Try my remake](https://thanvish-portfolio.vercel.app/adintel) · [Original Outskill demo](https://outskill-adintel.vaibhavsisinty.chatgpt.site/)

Open ../adintel.html in a browser. Run sort or select Format, Hook, Offer or Stage. Click any creative or group. Search filters the sample campaign. CSV exports all ads matching the search. Saved items live in the browser. No network access is needed.

This is an independent recreation using synthetic campaigns. Brand names identify sample scenarios. The photos are from Unsplash. The creatives are illustrative stills including video and carousel mockups. No Meta account, live ads, endorsements, sales or performance data are implied.

The model is a task-specific adaptation of IamBusy/OpenJev (v0.3.2 repository, historical v0.1 DecisionHead). It uses all-MiniLM-L6-v2 quantized ONNX text embeddings and a locally trained residual classifier. This is independent of the hosted Jev service. The 72 examples are synthetic text descriptors built from the same phrases used for training. The 288 decisions are computed before playback. They demonstrate workflow, not accuracy on real images or unseen ads. The breakdown scores are uncalibrated model probabilities. A 90 percent cutoff flags uncertain decisions.

To reproduce, run classify.py from this folder with Python 3.12, torch CPU, numpy, onnxruntime and tokenizers==0.21.4. Files model/model.onnx and model/tokenizer.json come from https://huggingface.co/Xenova/all-MiniLM-L6-v2 (Apache 2.0). The model source and upstream licenses are included. The complete frontend lives in ../adintel.html. Download the model files separately before running the Python script. Use onnx/model_quantized.onnx as model/model.onnx.

Reference https://outskill-adintel.vaibhavsisinty.chatgpt.site/
OpenJev https://github.com/IamBusy/OpenJev/blob/v0.3.2/src/openjev/model.py
