# NEDO-CUDA-CPP

Interactive cloth and soft-body simulation in C++ and CUDA, driven by the pretrained network of the
[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo).

- Native port of NeDO's solver: no Python or PyTorch at runtime, and no training
- Cloth, soft bodies, friction, self-collision, and protection against surfaces passing through each other
- Collision with animated characters and robots, garment stitches and attachments
- Real-time viewer with GLFW and OpenGL 3.3 shaders; vertices go from CUDA straight to OpenGL
- 20 scenes: 5 built in, plus the 15 examples of the NeDO repository

| | |
| --- | --- |
| ![Dress on a moving character](docs/images/jump.jpg) | ![Robot arm and T-shirt](docs/images/franka.jpg) |
| ![Three sheets on a sphere](docs/images/three-layers.jpg) | ![Teapot recovered from scrambled points](docs/images/teapot-random.jpg) |

## Contents

[Requirements](#requirements) · [Build on Windows](#build-on-windows) · [Build on Linux](#build-on-linux) ·
[Run](#run) · [Example data](#example-data-for-the-nedo-scenes) · [Controls](#controls) · [Gallery](#gallery) ·
[How it works](#how-it-works) · [Accuracy](#accuracy) · [Limits](#limits) · [Troubleshooting](#troubleshooting) ·
[Credits](#credits-and-license)

## Requirements

| | |
| --- | --- |
| GPU | NVIDIA GTX 16 / RTX 20 series or newer. GTX 900 and 10 series need CUDA 12 |
| CUDA Toolkit | 12.0 or newer |
| CMake | 3.20 or newer |
| Compiler | C++17. On Windows, a Visual Studio version that suits your CUDA version (see below) |
| Display | OpenGL 3.3 |
| Internet | For the first CMake run, which downloads GLFW 3.4 unless GLFW 3.3+ is installed |

The network weights (`assets/nedo-2026-12-28.bin`) are part of this repository.

**Visual Studio and CUDA versions**

| CUDA | Visual Studio |
| --- | --- |
| 12.0 - 12.3 | 2019, or 2022 before version 17.10 |
| 12.4 - 13.1 | 2019 or 2022 |
| 13.2 and newer | 2019, 2022 or 2026 |

Tested: Windows with an RTX 5090, CUDA 12.8 and Visual Studio 2019. Also compiled on Linux with CUDA 12.0 and 13.5.

## Build on Windows

In a command prompt:

```bat
git clone https://github.com/mmmovania/NEDO-CUDA-CPP.git
cd NEDO-CUDA-CPP
cmake -S . -B build -G "Visual Studio 16 2019" -A x64 -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release
```

For another Visual Studio, use `-G "Visual Studio 17 2022"` or `-G "Visual Studio 18 2026"`. Always pass `-G` when you
create a new build folder; otherwise CMake picks the newest Visual Studio, which your CUDA version may not support.

`native` builds for the GPU in this computer. Leave it out to build a program that also runs on other GPUs.

## Build on Linux

```bash
sudo apt install build-essential git cmake libgl-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev
git clone https://github.com/mmmovania/NEDO-CUDA-CPP.git
cd NEDO-CUDA-CPP
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
```

`nvcc` must be on `PATH`, or pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`.

## Run

Run the self-test first. It compares your GPU's results with the original NeDO code and should end with
`All checks passed.`

Windows:

```bat
build\Release\nedo_selftest assets\nedo-2026-12-28.bin tests\reference.txt
build\Release\nedo_app
```

Linux:

```bash
./build/nedo_selftest assets/nedo-2026-12-28.bin tests/reference.txt
./build/nedo_app
```

The console should report `CUDA/OpenGL interop: on`. More examples (on Linux, use `./build/nedo_app`):

```bat
build\Release\nedo_app --scene curtain
build\Release\nedo_app --scene drape --res 101 --iterations 15
build\Release\nedo_app --scene breakdancing --data D:\data\nedo-examples
build\Release\nedo_app --scene drape --frames 300 --screenshot drape.png
```

| Option | Meaning |
| --- | --- |
| `--scene NAME` | Scene name or number, 1-20 |
| `--data FOLDER` | Location of the NeDO example data |
| `--res N` | Built-in scenes: vertices per side of the cloth, or cells per side in the jelly pile |
| `--iterations N` | Network iterations per time step, 1-60 |
| `--weights FILE` | Other network weights |
| `--size W H` | Window size |
| `--frames N` | Stop after N frames and print the time per step |
| `--screenshot FILE` | With `--frames`: save the last frame as PNG |
| `--help` | List the options, controls and scenes |

## Example data for the NeDO scenes

Scenes 1-5, Sphere and the two beams work right away. The other NeDO scenes need NeDO's recorded garments and bodies:

1. Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0)
   (309 MB; the link comes from NeDO's README). Dropbox may wrap it in a second zip; unpack that too.
2. Put the folder next to this repository, or pass its location with `--data`:

```text
some-folder/
├── NEDO-CUDA-CPP/
└── nedo-examples/
    ├── ballet/
    ├── basketball/
    ├── ...
    └── two-layers/
```

The data has its own origins and terms. See the acknowledgements in NeDO's README before redistributing it.

## Controls

| Input | Action |
| --- | --- |
| Page Up / Page Down | Previous / next scene |
| 1-5 | Built-in scenes |
| Tab | List of scenes |
| Left drag | Pull cloth or jelly; orbit when nothing is hit |
| Shift + left drag | Move the sphere |
| Right drag / wheel | Orbit / zoom |
| Space / N / R | Pause / single step / restart |
| M | Scripted motion on or off |
| W / B | Wireframe / show or hide the animated body |
| + / - | More / fewer network iterations |
| H / Esc | Hide the help / quit |

## Gallery

These snapshots come from the slow CPU test build, which is why they show "CPU (fallback build)". Their fps and
timings say nothing about GPU speed.

### Built-in scenes

| | |
| --- | --- |
| ![Drape](docs/images/drape.jpg)<br>1. Drape | ![Three layers](docs/images/three-layers.jpg)<br>2. Three layers |
| ![Jelly pile](docs/images/jelly-pile.jpg)<br>3. Jelly pile | ![Curtain](docs/images/curtain.jpg)<br>4. Curtain |
| ![Trampoline](docs/images/trampoline.jpg)<br>5. Trampoline | |

### NeDO scenes

| | |
| --- | --- |
| ![Two layers](docs/images/two-layers.jpg)<br>6. Two layers | ![Basketball](docs/images/basketball.jpg)<br>7. Basketball |
| ![Jump](docs/images/jump.jpg)<br>9. Jump | ![Ballet](docs/images/ballet.jpg)<br>10. Ballet |
| ![Sphere](docs/images/sphere.jpg)<br>11. Sphere | ![Twist](docs/images/twist.jpg)<br>12. Twist |
| ![Franka](docs/images/franka.jpg)<br>13. Franka | ![Kick](docs/images/kick.jpg)<br>15. Kick |
| ![Squishy ball](docs/images/squishy-ball.jpg)<br>16. Squishy ball | ![Teapot random](docs/images/teapot-random.jpg)<br>17. Teapot random |
| ![Beam mass ratio](docs/images/beam-mass-ratio.jpg)<br>19. Beam mass ratio | |

To capture every scene on your own GPU (Windows), build the app and run `tools\snapshots.bat`. It replaces the images in
`docs/images` and writes the time per step of each scene to `snapshots/timings.txt`.

Not pictured: 8. Breakdancing, 14. Rumba, 18. Teapot flat, 20. Beam stiffness ratio.

## How it works

The network does not predict motion by itself. It replaces the optimizer inside a physics solver. Each time step:

1. Predict positions from velocity and gravity.
2. Repeat 5 to 40 times, depending on the scene:
   - compute the energy gradient (force) on every vertex: stretch, bending, volume, contact, friction;
   - run the network (113,574 parameters), which returns a direction per vertex and a step size;
   - move the vertices, shortening any move that would pass through another surface.
3. Update the velocities.

| File | Contents |
| --- | --- |
| `src/sim/solver.h` | Interface to use from your own program. Contains no CUDA types |
| `src/sim/solver.inl` | The time step |
| `src/sim/network.h` | The neural network |
| `src/sim/energy.h` | Forces |
| `src/sim/collision.h` | Collision search, contact, pass-through protection |
| `src/sim/meshbody.h` | Animated bodies, stitches, attachments |
| `src/sim/world.h` | Meshes and materials: `addCloth`, `addSoftBody` |
| `src/sim/platform.h` | Runs each kernel with CUDA, or as a CPU loop |
| `src/app/scenes.cpp` | Built-in scenes. Start here to make your own |
| `src/app/original_scenes.cpp` | The NeDO scenes |
| `src/app/renderer.cpp`, `shaders/` | OpenGL 3.3 renderer |

### Other weights

`assets/nedo-2026-12-28.bin` is NeDO's `checkpoints/2026-12-28.pt` stored as plain float32. To convert another checkpoint
with the same network shape (needs PyTorch):

```bash
python tools/export_weights.py path/to/checkpoint.pt assets/my-weights.bin
./build/nedo_app --weights assets/my-weights.bin
```

## Accuracy

`nedo_selftest` compares this solver with results recorded from the original NeDO code. Measured on an RTX 5090:

| Test | Moved | Largest difference |
| --- | --- | --- |
| Network output | | 0.0006 % |
| Folding cloth with self-contact, 60 steps | 199.6 mm | 0.124 mm |
| Hanging soft block, 60 steps | 8.6 mm | 0.0004 mm |

`tools/make_reference.py` made the recording. It replaces NeDO's GPU-only collision search with an exact brute-force one.

## Limits

- Basketball, breakdancing and kick: NeDO also lets the skin give way under tight clothing. Here the body is rigid, as with
  NeDO's `--no-deformable-body`.
- Teapot random starts from different random points than NeDO's.
- The floor under the characters is only drawn; it does not stop cloth.
- Colliders are planes, spheres, capsules (not drawn) and one closed animated mesh per scene. No rigid bodies or joints.
- A very fast collider can still push through cloth.
- Kick (about 6.5 million candidate contact pairs) and squishy ball (76,309 vertices) are heavy.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| `CMake could not use CUDA with this Visual Studio` | Delete the build folder and pass `-G` with a Visual Studio from the table above |
| `No CUDA toolset found` | CUDA was installed without its Visual Studio plug-in. Use the NMake build below |
| `native` is not accepted | Pass your GPU's number instead, such as `-DCMAKE_CUDA_ARCHITECTURES=120` for the RTX 50 series |
| `this scene needs NeDO's example data` | See [Example data](#example-data-for-the-nedo-scenes) |
| `CUDA/OpenGL interop unavailable` | The window runs on another GPU. The app still works, but slower. On laptops, set it to use the NVIDIA GPU |
| Slow motion | Press `-`, or lower `--res`. The app slows down instead of skipping steps |
| Warnings `C4819` or `#221-D` | They come from NVIDIA's headers and are harmless |

**NMake build:** open "x64 Native Tools Command Prompt for VS 2019" and run:

```bat
cmake -S . -B build-nmake -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build-nmake
build-nmake\nedo_app
```

**CPU build:** `-DNEDO_CUDA=OFF` builds a slow version without CUDA, for testing. It needs C++20.

## Credits and license

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for details.

- [NeDO](https://github.com/zhojyu/nedo) by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen: the method,
  the network, the weights and the example scenes
- [Newton](https://github.com/newton-physics/newton): the pass-through protection (Divide-and-Truncate)
- [NeDO-Web-Sim](https://github.com/scottstts/NeDO-Web-Sim): contact handling for deep penetration, and material presets
- [GLFW](https://www.glfw.org), [glad](https://github.com/Dav1dde/glad) and [stb](https://github.com/nothings/stb)

If you use this in research, please cite the NeDO paper:

```bibtex
@article{zhou2026nedo,
  title={Neural Deformable Optimizer},
  author={Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  journal={arXiv preprint arXiv:2612.31513},
  year={2026},
  url={https://arxiv.org/abs/2612.31513},
}
```
