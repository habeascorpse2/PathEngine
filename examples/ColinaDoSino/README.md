# Projeto de Exemplo — Colina do Sino (Fase 1-1) & Pátio Prismático

Esta pasta contém o projeto de exemplo completo da **PathEngine / PathGame Studio**, organizado no padrão de projeto do editor (`project.json` + `assets/`).

## Conteúdo da Pasta

- [`project.json`](./project.json): Manifesto do projeto (carrega automaticamente a cena principal **Colina do Sino — Fase 1-1**).
- `assets/scripts/`: Todos os 15 scripts Rhai do jogo e do Pátio Prismático:
  - `marco_platformer.rhai`, `player_third_person.rhai`
  - `question_block.rhai`, `brick_block.rhai`, `powerup_pickup.rhai`, `coin_pickup.rhai`, `green_star.rhai`, `spring_pad.rhai`, `moving_platform.rhai`, `goal_flagpole.rhai`
  - `enemy_patrol.rhai`, `enemy_piranha.rhai`
  - `floating_relic.rhai`, `interactive_orb.rhai`, `beacon_pulse.rhai`
- `assets/models/`: Modelo 3D procedural em GLB (`arcane_relic.glb`).
- `assets/Materials/`: Materiais PBR Disney iniciais em `.mat.json` (Ouro Puro, Aço Escovado, Pintura Automotiva Vermelha, Vidro Cristal, Mármore Branco, Veludo Real).
- `assets/Scenes/`: Cenas do exemplo em `.scene.json` (quando exportadas) ou reconstruídas diretamente pelos presets `World1_1` / `PrismaticCourtyard`.
- `assets/Prefabs/`, `assets/Textures/`, `assets/Audio/`: Pastas prontas para prefabs, texturas e áudios criados ou importados no projeto.

## Como Abrir no Editor

1. Inicie o **PathGame Studio** (ele abre sempre em branco por padrão).
2. Na tela inicial do viewport ou em **Arquivo → Abrir Projeto de Exemplo (Colina do Sino)**, clique para carregar esta pasta (ou escolha `examples/ColinaDoSino` em **Arquivo → Abrir Projeto...**).
3. Pressione **F5** (ou clique em **Play**) para abrir a janela de jogo em **Path Tracer**.
