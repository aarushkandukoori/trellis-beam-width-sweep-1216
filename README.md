# Beam Width Sweep for a Toy Bitshift Trellis Quantizer

On synthetic Gaussian data at 1 bit per element, the demo measures how the distortion of a toy bitshift trellis quantizer changes as the beam width grows toward exhaustive Viterbi search, for 64, 256 and 1024 trellis states.

Inspired by Gordon et al., MiSTiQ: MicroScaling Trellis Quantization for Extreme KV Cache Compression (arXiv:2611.21216). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/trellis-beam-width-sweep-1216/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Coding rate (bits per element) | 1.0 |
| Length of each sequence (elements) | 128 |
| Number of synthetic sequences | 16 |
| Scalar 1-bit Lloyd-Max MSE (per element) | 0.34967 |
| Gaussian rate-distortion bound at 1 bit (MSE) | 0.25 |
| Viterbi MSE, 64 states (per element) | 0.34682 |
| Viterbi MSE, 256 states (per element) | 0.33165 |
| Viterbi MSE, 1024 states (per element) | 0.34313 |
| Greedy (beam 1) MSE, 256 states (per element) | 0.9278 |
| Smallest beam within 1% of Viterbi, 64 states | 32 |
| Smallest beam within 1% of Viterbi, 256 states | 64 |
| Smallest beam within 1% of Viterbi, 1024 states | 128 |

- On 16 synthetic Gaussian sequences coded at 1 bit per element, exhaustive Viterbi search gave MSE of 0.3468, 0.3316 and 0.3431 for 64, 256 and 1024 trellis states.
- Each of these is a little below the scalar 1-bit Lloyd-Max MSE of 0.3497 and still well above the Gaussian rate-distortion bound of 0.2500.
- Greedy search (beam width 1) did far worse, with MSE between 0.8909 and 0.9281 across the three state sizes.
- The smallest beam within 1 percent of Viterbi grew from 32 to 64 to 128 as the trellis grew from 64 to 256 to 1024 states.
- As a share of all states, that beam fell from 0.500 to 0.250 to 0.125, so in this toy the needed beam grew more slowly than the number of states.

## Limits

- This is a toy illustration on synthetic Gaussian data that the code generates, with one fixed seed and only 16 short sequences. Small differences, such as Viterbi at 1024 states doing worse than at 256 states, may not hold for other seeds.
- The trellis, the hash that picks reconstruction values and the search are simplified stand-ins. They are not the paper's quantizer, its data or its settings.
- It is not a test of the paper's method and says nothing about how that method performs in practice.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
