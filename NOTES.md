# Architectural Design & Optimization Notes

1. **Byte-Level Byte-Pair Encoding (BBPE)**: Replaced the raw byte mapping with a trained BBPE tokenizer mapped to a 2048-token vocabulary window, accelerating text compression and significantly protecting context capacity.
2. **Pre-Activation RMSNorm Scaling**: Swapped standard LayerNorm out for Pre-RMSNorm architectures across structural block entries, simplifying mathematical variance steps to clear ultra-stable training pathways.
3. **SwiGLU Gated Multipliers with Dynamic Bottlenecks**: Replaced traditional MLP layers with gated linear components driven by SiLU activations, constraining the internal dimension expansion to $2 \times n\_embd$ to systematically check parameter storage density.
4. **Geometric Rotary Position Embeddings (RoPE)**: Stripped absolute token tracking lookup matrices out completely, embedding dynamic, relative coordinate rotation matrices right into Query and Key tensors.
5. **Cross-Layer Parameter Weight Tying**: Tied the final linear projection lookup table directly to the input token token embeddings matrix, saving approximately 393,216 distinct variables.
6. **Unified AdamW Regularization Profile**: Stabilized parameter updates by separating structural 1D normalizations from weight decay execution while stretching the gradient memory tracking parameters ($\beta_2 = 0.95$).
7. **Divisible Parameter Configuration Balance**: Configured active dimensionality metrics perfectly to a 4-layer, 6-head sequence running an embedding width of 192 channels ($192 \div 6 = 32$ channels per head).