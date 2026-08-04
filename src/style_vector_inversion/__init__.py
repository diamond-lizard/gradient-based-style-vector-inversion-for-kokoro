"""style_vector_inversion: gradient-based style-vector inversion for Kokoro-82M.

Derives a personalized Kokoro-82M voice pack by optimizing a single small
conditioning vector against a frozen, unmodified pretrained model, using a
content-independent perceptual loss computed against reference recordings of
a target speaker.
"""
