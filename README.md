# ☁️ cloudpurge

Remove clouds from Planet imagery using Sentinel-2 as infill.

O cloudpurge empilha uma imagem Planet (alta resolução, com nuvens) sobre uma Sentinel-2 (sem nuvens) do mesmo local. Detecta as nuvens no Planet, abre um buraco nelas — incluindo o haze ao redor — e deixa os pixels limpos do Sentinel aparecerem por baixo, como uma janela. A transição entre as duas camadas é suave, com um gradiente configurável.

![Banner](assets/banner_cloud.png)

---

## Como funciona

```
Planet (com nuvem)          Sentinel (limpo)            Resultado
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ ████████░░░█████ │    │ ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒│    │ ████████▒▒▒█████ │
│ ███████░░░░░████ │ +  │ ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒│ =  │ ███████▒▒▒▒▒████ │
│ ████████░░░█████ │    │ ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒│    │ ████████▒▒▒█████ │
│ ██████████████████│    │ ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒│    │ ██████████████████│
└──────────────────┘    └──────────────────┘    └──────────────────┘
  ░ = nuvem → vira buraco                        ▒ = Sentinel visível
                                                     pela janela
```

1. **Pareia** as imagens Planet↔Sentinel por localização (IoU em EPSG:4326)
2. **Reprojeta** o Sentinel para o grid exato do Planet (pixel a pixel, mesmo CRS e transform)
3. **Detecta nuvem** no Planet usando [OmniCloudMask](https://github.com/kbgg/omnicloudmask)
4. **Abre o buraco** — dilata a máscara em 15px para remover haze residual ao redor da nuvem
5. **Ajusta brilho** do Sentinel via histogram matching, usando pixels longe da nuvem como referência
6. **Composita** com feathering de 30px — gradiente suave na borda do buraco para transição invisível

---

## Exemplos

![img1](assets/imagem1.png)

![img2](assets/imagem2.png)

![img3](assets/imagem3.png)

![img4](assets/imagem4.png)

---

## Instalação

```bash
pip install rasterio numpy scipy omnicloudmask rich
```

> **Nota:** `omnicloudmask` requer PyTorch. Veja [instruções de instalação](https://github.com/kbgg/omnicloudmask#installation).

---

## Uso

### Par único

```bash
python cloudpurge.py --planet imagem_planet.tif --sentinel imagem_sentinel.tif -o ./output
```

### Batch (pastas)

```bash
python cloudpurge.py --planet-dir ./planet/ --sentinel-dir ./sentinel/ -o ./output
```

O pareamento é automático — o script compara os bounding boxes de cada arquivo e associa por maior sobreposição. Arquivos Planet sem par Sentinel compatível são pulados com aviso.

> **Convenção de extensão:** Planet = `.tiff`, Sentinel = `.tif`

---

## Parâmetros

| Flag | Default | Descrição |
|------|---------|-----------|
| `--planet` | — | Caminho para um Planet .tif |
| `--sentinel` | — | Caminho para um Sentinel .tif |
| `--planet-dir` | — | Pasta com Planet .tiff |
| `--sentinel-dir` | — | Pasta com Sentinel .tif |
| `-o, --output` | `./output` | Diretório de saída |
| `--no-mask` | `false` | Não salvar o GeoTIFF da máscara de nuvem |
| `--cloud-classes` | `1,3` | Classes do OmniCloudMask tratadas como nuvem |
| `--erode` | `15` | Pixels extras de erosão ao redor da nuvem (remove haze) |
| `--feather` | `30` | Largura do gradiente de transição Planet↔Sentinel |

### Ajuste fino

- **Muita nuvem residual na borda?** Aumente `--erode` (ex: 25)
- **Transição visível?** Aumente `--feather` (ex: 50)
- **Perdendo detalhe do Planet?** Diminua `--erode` (ex: 5)
- **Quer incluir sombras de nuvem?** Adicione a classe: `--cloud-classes 1,2,3`

---

## Saídas

Para cada par processado:

| Arquivo | Descrição |
|---------|-----------|
| `{nome}_limpo.tif` | Imagem final compositada (Planet + Sentinel) |
| `{nome}_mascara.tif` | Máscara de nuvem do OmniCloudMask (uint8) |

Ambos mantêm o CRS, transform e metadados do Planet original.

---

## Requisitos

- Python ≥ 3.10
- rasterio
- numpy
- scipy
- omnicloudmask (+ PyTorch)
- rich *(opcional, para interface bonita no terminal)*

---

## Limitações

- Requer que o Sentinel cubra a área nublada do Planet — onde não cobre, o pixel original é mantido
- O Sentinel tem resolução menor (10m vs 3-5m do Planet) — o infill é visualmente mais suave
- O histogram matching assume iluminação relativamente uniforme entre as datas de captura
- Imagens com mais de ~80% de nuvem podem não ter referência suficiente para o ajuste de brilho

---

## Licença

MIT