# -- checking dimension error __
test_tensor = torch.rand(2,3,32,32)
print(f'test tensor shape: {test_tensor.shape}')
vit = ViT(mparams=ModelParameters(patch_size=4, inner_dim=192, transformer_layers=12, num_head=3, embed_dropout=0.1, attn_dropout=0.0, mlp_dropout=0.1), hparams=Hyperparameters(batch_size=1024, out_classes=10, epochs=10, learning_rate=5e-4*(1024/512), weight_decay=0.05), img_info=ImageParams(width=32, height=32, in_channel=3))
output = vit.forward(test_tensor)
print(f'Output Shape: {output.shape}')