# Feynman Path Integral Simulation with MPI

## Overview
This project implements a numerical simulation of **Quantum Mechanics** using **Feynman's Path Integral Approach** (Sum Over Histories). It visualizes how a quantum wavefunction evolves over time by summing the contributions of all possible paths.

The simulation is accelerated using **MPI (Message Passing Interface)** to parallelize the computational workload across multiple processors.

**Author:** Chihyen Hsieh  
**Tech Stack:** Python, mpi4py, NumPy, Matplotlib

---

## Physics Background
[cite_start]In contrast to the Schrödinger equation, Feynman's approach considers that a particle travels from point A to point B via **every possible path**[cite: 108]. The probability amplitude is determined by the superposition of these paths.

This program simulates two scenarios:
1.  [cite_start]**Free Particle:** Observing wave packet dispersion governed by Heisenberg's Uncertainty Principle[cite: 171].
2.  [cite_start]**Constant Force:** Observing the translational acceleration of the wave packet[cite: 223].

## Key Features
* [cite_start]**Parallel Computation:** Uses **Domain Decomposition** to split the spatial grid ($x$) into sub-segments, distributing integration tasks among MPI ranks [cite: 128-129].
* [cite_start]**Propagators:** Implements specific propagators $K(x_b, x_a, t)$ for both free particles and constant force fields[cite: 122].
* [cite_start]**Visualization:** Includes a Jupyter Notebook to process time-step data and generate GIF animations of the propagation[cite: 133].

## Results
### 1. Free Particle Propagation
[cite_start]As verified in the simulation, a smaller initial width ($\Delta$) results in a larger momentum uncertainty ($\Delta p$), causing the wave packet to disperse more rapidly[cite: 171, 174].

[/Users/xiezhiyan/Documents/MPI-Feynman-Path-Integral/images/psi_animation_free_particle.gif](https://github.com/mileshsieh-518/MPI-Feynman-Path-Integral/blob/main/images/psi_animation_free_particle.gif)

### 2. Effect of Constant Force
The simulation demonstrates that an external constant force affects the **translational motion** (acceleration) of the packet but does not alter its internal rate of dispersion [cite: 222-224].

/Users/xiezhiyan/Documents/MPI-Feynman-Path-Integral/images/psi_animation_constant_force.gif

## Usage

### Prerequisites
* Python 3.x
* MPI implementation (MPICH or OpenMPI)
* Python libraries: `mpi4py`, `numpy`, `matplotlib`

### Running the Simulation
To run the free particle simulation with 4 processors:
```bash
mpiexec -n 4 python src/free_particle.py
