import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from configs import base_hparams as H
from gynmm.models.fusion import FusionModule
from gynmm.explainability import GradCAM
from gynmm.types import ModelOutput
from run_paper import validate_splits

def test_cross_attention_padding_and_gradients(monkeypatch):
    monkeypatch.setattr(H,'PROJECTION_DIM',256);monkeypatch.setattr(H,'CROSS_ATTENTION_DROPOUT',0.)
    m=FusionModule('token_region_cross_attention').eval()
    v=torch.randn(2,49,256,requires_grad=True);t=torch.randn(2,7,256,requires_grad=True)
    mask=torch.tensor([[1,1,1,1,0,0,0],[1,1,1,1,1,0,0]])
    out,gate,attn=m(v.mean(1),t.mean(1),v,t,mask)
    assert out.shape==(2,512) and gate is None
    t2=t.detach().clone();t2[~mask.bool()]=1000
    altered,_,_=m(v.mean(1),t2.mean(1),v,t2,mask)
    torch.testing.assert_close(out,altered)
    out.square().mean().backward();assert torch.isfinite(v.grad).all() and torch.isfinite(t.grad).all()

def test_gate_semantics(monkeypatch):
    monkeypatch.setattr(H,'PROJECTION_DIM',256);m=FusionModule('gated')
    torch.nn.init.zeros_(m.gate[0].weight);torch.nn.init.zeros_(m.gate[0].bias)
    v=torch.randn(2,256);t=torch.randn(2,256)
    out,g,_=m(v,t,None,None,None)
    torch.testing.assert_close(out,.5*t+.5*v);torch.testing.assert_close(g,torch.full_like(g,.5))

def test_vgg_output_without_pretrained_download(monkeypatch):
    from gynmm.models.encoders import ImageEncoder
    monkeypatch.setattr(H,'USE_IMAGENET_PRETRAINED',False);monkeypatch.setattr(H,'PROJECTION_DIM',256)
    m=ImageEncoder('vgg11').eval()
    with torch.no_grad():o=m(torch.randn(1,3,224,224))
    assert o['tokens'].shape==(1,49,256) and o['after_feature'].shape==(1,256)

def test_split_patient_mismatch_rejected():
    f=pd.DataFrame({'sample_id':['A']});s=pd.DataFrame({'sample_id':['B'],'split':['test'],'fold':[0]})
    with pytest.raises(ValueError):validate_splits(f,s)

def test_gradcam_hooks_close_and_finite():
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.conv=torch.nn.Conv2d(3,4,3,padding=1);self.fc=torch.nn.Linear(4,2)
        def forward(self,image,**kwargs):return ModelOutput(logits=self.fc(self.conv(image).relu().mean((2,3))))
    model=Toy().eval();cam=GradCAM(model,model.conv)
    try:
        a=cam({'image':torch.randn(1,3,16,16)},1);assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    finally:cam.close()
    assert not model.conv._forward_hooks and not model.conv._backward_hooks

def test_profiles_preserve_stage_differences():
    p=Path(__file__).resolve().parents[1]/'profiles'
    image=json.loads((p/'vgg11.json').read_text());text=json.loads((p/'bert_base_chinese.json').read_text());fusion=json.loads((p/'token_region_cross_attention.json').read_text())
    assert image['PROJECTION_DIM']==text['PROJECTION_DIM']==512
    assert fusion['PROJECTION_DIM']==256 and fusion['CROSS_ATTENTION_HEADS']==2

def test_integrated_gradients_matches_linear_embedding_model(monkeypatch):
    from gynmm.explainability import _integrated_gradients_text
    class Encoder(torch.nn.Module):
        def __init__(self):super().__init__();self.emb=torch.nn.Embedding(8,4)
        def word_embeddings(self,ids):return self.emb(ids)
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.text_encoder=Encoder()
        def forward(self,inputs_embeds,attention_mask,**kwargs):
            score=(inputs_embeds*attention_mask.unsqueeze(-1)).sum((1,2))
            return ModelOutput(logits=torch.stack([score*0,score],1))
    monkeypatch.setattr(H,'IG_TARGET_CLASS',1);m=Toy().eval()
    ids=torch.tensor([[1,2,3]]);mask=torch.tensor([[1,1,0]])
    result=_integrated_gradients_text(m,{'input_ids':ids,'attention_mask':mask},8)
    expected=(m.text_encoder.emb(ids)*mask.unsqueeze(-1)).sum(-1).detach().numpy()[0]
    expected=expected/(np.abs(expected).max()+1e-12)
    np.testing.assert_allclose(result,expected,atol=1e-6)

def test_vgg_gradcam_real_classifier(monkeypatch):
    from gynmm.models.model import ImageClassifier
    monkeypatch.setattr(H,'USE_IMAGENET_PRETRAINED',False);monkeypatch.setattr(H,'PROJECTION_DIM',256)
    model=ImageClassifier('vgg11').eval();cam=GradCAM(model,model.target_layer)
    try:
        result=cam({'image':torch.randn(1,3,224,224)},1)
        assert result.shape==(224,224) and np.isfinite(result).all()
    finally:cam.close()

def test_focal_loss_value_and_gradient(monkeypatch):
    from gynmm.losses import build_loss
    from gynmm.types import ModelSpec
    monkeypatch.setattr(H,'FOCAL_GAMMA',1.5)
    logits=torch.tensor([[.4,-.3],[-.6,.8],[.2,.1]],requires_grad=True);labels=torch.tensor([0,1,1])
    loss=build_loss(ModelSpec(task='image'))(ModelOutput(logits=logits),labels)
    ce=torch.nn.functional.cross_entropy(logits,labels,reduction='none')
    expected=((1-torch.exp(-ce))**1.5*ce).mean()
    torch.testing.assert_close(loss.total_loss,expected)
    actual_grad=torch.autograd.grad(loss.total_loss,logits,retain_graph=True)[0]
    expected_grad=torch.autograd.grad(expected,logits)[0]
    torch.testing.assert_close(actual_grad,expected_grad)

def test_rejects_unsupported_fusion():
    with pytest.raises(ValueError):FusionModule('unsupported')

def test_tiny_image_training_and_checkpoint(tmp_path,monkeypatch):
    from PIL import Image
    from gynmm.training import train_fold
    from gynmm.types import ModelSpec
    for name,value in {'USE_IMAGENET_PRETRAINED':False,'USE_AMP':False,'EPOCHS':1,'BATCH_SIZE':2,'NUM_WORKERS':0,'IMAGE_SIZE':32,'PROJECTION_DIM':32}.items():monkeypatch.setattr(H,name,value)
    rows=[]
    rng=np.random.default_rng(42)
    for i in range(8):
        path=tmp_path/f'synthetic_{i}.png';Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(path)
        rows.append(dict(sample_id=f'SYN{i}',image_path=str(path),text='synthetic',label=i%2,source='synthetic',pregnancy=0))
    frame=pd.DataFrame(rows)
    result=train_fold(ModelSpec(task='image',image_backbone='resnet18',code='resnet18'),frame.iloc[:4],frame.iloc[4:6],frame.iloc[6:],tmp_path/'fold_1',1,evaluate_test=True)
    assert (tmp_path/'fold_1/best.pth').is_file()
    prediction=pd.read_csv(tmp_path/'fold_1/test_predictions.csv')
    assert set(prediction.sample_id)=={'SYN6','SYN7'} and np.isfinite(prediction.probability).all()
    assert np.isfinite(result['test_auc'])
