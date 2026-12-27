# VOIDSTRIKE

A 3D wave shooter built from scratch in **C++26** — no engine, no asset pipeline.

![gameplay](shot.png)

## Features

- **Rendering:** OpenGL 3.3 core profile via SDL3 — one dynamic vertex buffer, one shader
- **Gameplay:** mouse-look FPS, WASD + jump, hitscan rifle with magazine/reload
- **Enemies:** three enemy types with escalating waves
- **Effects:** particles and point lights

## C++26 features used

| Feature | Usage |
|---------|-------|
| Contracts | math, spawning, and simulation invariants |
| `std::inplace_vector` | enemies / projectiles / particles / flashes |
| `std::function_ref` | non-owning per-entity iteration |
| `= delete("reason")` | non-copyable `Game` / `Renderer` |
| `static_assert` in `constexpr` function | P2593R1 |

## Build

```sh
make   # g++ -std=c++26 -fcontracts ... -lSDL3 -lGL
```

Requires: GCC with C++26 + contracts support, SDL3, OpenGL.

## Screenshots

![gameplay 2](shot2.png)