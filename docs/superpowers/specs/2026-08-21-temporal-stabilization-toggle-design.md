# Design: TemporalStabilizedAnimeGAN Toggle no CartoonizerPipeline

**Data:** 2026-08-21  
**Status:** Aprovado

## Contexto

O `CartoonizerPipeline` usa `AnimeGANEngine` (processamento em batch, sem estado temporal). O `TemporalAnimeGANEngine` — que encapsula o `TemporalStabilizedAnimeGAN` com RAFT optical flow para eliminar flickering — existe no módulo mas não está conectado ao pipeline.

## Objetivo

Integrar `TemporalStabilizedAnimeGAN` ao `CartoonizerPipeline` via toggle em `PipelineConfig`, sem alterar o loop de execução do pipeline.

## Decisões de Design

### Toggle em `PipelineConfig`

Novo campo com padrão ativo:

```python
use_temporal_stabilization: bool = True
```

### Seleção do Engine em `CartoonizerPipeline.__init__`

```python
self.engine = (
    TemporalAnimeGANEngine(config)
    if config.use_temporal_stabilization
    else AnimeGANEngine(config)
)
```

### Interface Uniforme via `process_batch` em `TemporalAnimeGANEngine`

Adiciona método que itera frame-a-frame e acumula bytes, tornando os dois engines intercambiáveis:

```python
def process_batch(self, batch_frames: list) -> bytes:
    result = bytearray()
    for frame in batch_frames:
        result += self.process_frame(frame)
    return bytes(result)
```

O estado temporal (`prev_orig_frame`, `prev_stylized_frame`) é mantido automaticamente pelo `process_frame` existente — nenhuma mudança necessária nele.

### `CartoonizerPipeline.execute()` — sem alterações

O loop de execução continua idêntico: `self.engine.process_batch(batch)`. A distinção temporal fica encapsulada dentro do engine.

## Trade-offs Considerados

| Abordagem | Resultado |
|-----------|-----------|
| Branch em `execute()` | Descartada — lógica duplicada na orquestração |
| Interface uniforme via `process_batch` | **Escolhida** — `execute()` intocado, engines intercambiáveis |
| Protocol/ABC explícito | Descartada — boilerplate desnecessário para 2 classes |

## Escopo

- **Alterações:** `PipelineConfig`, `CartoonizerPipeline.__init__`, `TemporalAnimeGANEngine` (novo método)
- **Sem alterações:** `execute()`, `process_frame()`, `TemporalStabilizedAnimeGAN`, `FlowWarper`, demais classes
