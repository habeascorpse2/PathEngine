# PathEngine — PathGame Studio 3D

Engine 3D em Rust com pipeline focado em **Path Tracing PBR (Disney Principled BSDF)**, janela de **Editor sempre em Rasterização rápida** (abrindo sempre em branco) e janela de **Play dedicada em Path Tracer**.

## Principais Recursos

- **Início em Branco & Projetos Isolados**:
  - Ao abrir o **PathGame Studio**, o editor inicia completamente em branco (sem projeto aberto e sem criar pastas soltas na raiz).
  - Use **Arquivo → Novo Projeto...**, **Arquivo → Abrir Projeto...** ou **Arquivo → Abrir Projeto de Exemplo (Colina do Sino)** (também disponível na tela inicial).
- **Projeto de Exemplo (`examples/ColinaDoSino/`)**:
  - Todos os assets de exemplo criados (15 scripts Rhai, modelo `arcane_relic.glb`, materiais Disney PBR `.mat.json`, fases **Colina do Sino — Fase 1-1** e **Pátio Prismático**) ficam organizados na pasta [`examples/ColinaDoSino/`](./examples/ColinaDoSino).
- **Renderização & Integradores**:
  - **ReSTIR PT**, **ReSTIR DI**, **Path Tracing + NEE** e **Pure Path Tracing (MIS)** (amostragem aleatória de 1 fonte de luz por bounce com Power Heuristic).
  - **Denoisers**: **SVGF (Temporal + À-Trous)**, **NVIDIA OptiX AI Denoiser** (carregado dinamicamente via `libcuda.so.1` / `libnvoptix.so.1`, com fallback automático para SVGF) ou Desligado.
  - **Tone Mapping**: AgX, ACES Filmic e Reinhard.
  - **Editor** em Rasterização simples (com suporte a transparência) e **Play Mode** em janela separada configurável (padrão `888×500`).
- **Materiais, Geometria, Animação & Gameplay**:
  - Presets **Disney PBR** (opacos e transparentes) com cópia individual por objeto + **Pelos/Fur** procedural (gravidade, tamanho e animação).
  - Árvore de objetos, **Prefabs** estilo Unity (arrastar e soltar), importação de **FBX** (binário/ASCII já animados), **GLB** e **GLTF**.
  - Editor de animação com esqueleto, janela de **Scripts Rhai**, janela de **Materiais**, **Áudio espacial**, física `rapier3d` e controles exclusivos de **Mouse e Teclado**.

## Instalação no Ubuntu

### Opção 1: Clonando o repositório
```bash
git clone https://github.com/habeascorpse2/PathEngine.git
cd PathEngine
./install.sh
```

### Opção 2: Instalação standalone com o script
```bash
chmod +x install.sh
./install.sh --dir ~/PathEngine
```

Consulte opções adicionais com `./install.sh --help`.

### Requisitos
- **Ubuntu 22.04+ / 24.04+** com driver **Vulkan** funcional.
- Opcional: **Driver proprietário NVIDIA** para acelerar o **NVIDIA OptiX AI Denoiser** (em outras GPUs, o denoiser **SVGF** funciona normalmente).

## Como Executar

Após a instalação:

```bash
pathgame-studio
```

Ou via Cargo:

```bash
cargo run --release --bin pathgame_engine
```

Exemplo em modo headless (CLI):

```bash
pathgame-studio --screenshot captura.png --integrator pt-pure --denoiser optix --frames 8 --width 1280 --height 720
```
