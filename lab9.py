import time
import torch
import textwrap
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
 
MODELO          = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MAX_NOVOS_TOKENS = 100
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"
 
print("=" * 60)
print("LABORATÓRIO 10 — RAG + QLoRA + FlashAttention + KV Cache")
print("=" * 60)
print(f"dispositivo: {DEVICE}\n")
 
 
def mb(bytes_val):
    return bytes_val / (1024 ** 2)
 
 
def memoria_vram_atual():
    if DEVICE == "cuda":
        return mb(torch.cuda.memory_allocated())
    return 0.0
 
 
def pico_vram():
    if DEVICE == "cuda":
        return mb(torch.cuda.max_memory_allocated())
    return 0.0
 
 
def resetar_pico():
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
 
 
print("=" * 60)
print("PASSO 1 — Ingestão Eficiente: QLoRA 4-bit")
print("=" * 60)
 
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
 
tokenizer = AutoTokenizer.from_pretrained(MODELO)
tokenizer.pad_token = tokenizer.eos_token
 
resetar_pico()
vram_antes = memoria_vram_atual()
 
print(f"carregando modelo: {MODELO}")
modelo_sem_flash = AutoModelForCausalLM.from_pretrained(
    MODELO,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
modelo_sem_flash.config.use_cache = False
 
vram_carga = pico_vram() - vram_antes
print(f"VRAM apos carga quantizada (4-bit NF4): {vram_carga:.1f} MB")
print(f"parametros totais : {sum(p.numel() for p in modelo_sem_flash.parameters()):,}")
 
 
print("\n" + "=" * 60)
print("PASSO 2 — Simulando RAG Massivo (~12.000 tokens)")
print("=" * 60)
 
CAPITULOS_MEDICOS = [
    """CAPÍTULO 1 — NEUROLOGIA CLÍNICA E CEFALEIAS
    
    A cefaleia é uma das queixas mais comuns na prática clínica, afetando aproximadamente 
    50% da população adulta mundial. A classificação das cefaleias pela Sociedade Internacional 
    de Cefaleias (IHS) divide-as em primárias e secundárias. As cefaleias primárias incluem 
    enxaqueca, cefaleia tensional e cefaleia em salvas. As secundárias são sintomáticas de 
    outras condições, como hipertensão intracraniana, meningite ou hemorragia subaracnoidea.
    
    A enxaqueca afeta cerca de 12% da população geral e até 25% das mulheres em idade fértil. 
    Caracteriza-se por crises recorrentes de dor de cabeça unilateral, pulsátil, de intensidade 
    moderada a grave, acompanhada por fotofobia, fonofobia e náusea. A aura, presente em 
    aproximadamente 30% dos casos, manifesta-se como sintomas neurológicos transitórios 
    precedendo a cefaleia, geralmente visuais (escotoma cintilante, fotopsias). O tratamento 
    agudo de escolha são os triptanos (sumatriptana, rizatriptana, eletriptana), que atuam 
    como agonistas seletivos dos receptores serotoninérgicos 5-HT1B/1D, promovendo 
    vasoconstrição das artérias meníngeas e inibindo a liberação de neuropeptídeos inflamatórios.
    
    A cefaleia tensional é o tipo mais prevalente, caracterizada por dor em pressão bilateral, 
    de intensidade leve a moderada, sem piora com atividade física e sem náusea ou vômito 
    proeminentes. O tratamento inclui AINEs, paracetamol e técnicas de relaxamento muscular. 
    Em casos crônicos (mais de 15 dias por mês), o amitriptilina em doses baixas (10-75mg) 
    é o profilático de escolha com maior nível de evidência.
    
    A cefaleia em salvas (cluster headache) é considerada a mais dolorosa das cefaleias primárias. 
    Ocorre em períodos de 2-12 semanas com remissões prolongadas. A dor é estritamente unilateral, 
    periorbitária, de intensidade excruciante, com duração de 15-180 minutos, acompanhada de 
    sintomas autonômicos ipsilaterais: lacrimejamento, hiperemia conjuntival, ptose, miose, 
    congestão nasal e sudorese facial. O oxigênio a 100% em alto fluxo (12-15 L/min por 15 minutos) 
    e sumatriptana subcutânea são os tratamentos abortivos mais eficazes.""" * 8,
 
    """CAPÍTULO 2 — CARDIOLOGIA E INSUFICIÊNCIA CARDÍACA
    
    A insuficiência cardíaca (IC) é uma síndrome clínica resultante de qualquer anormalidade 
    estrutural ou funcional do coração que prejudique sua capacidade de bombear sangue de forma 
    adequada às demandas metabólicas dos tecidos. A IC afeta mais de 26 milhões de pessoas 
    no mundo, com prevalência crescente em função do envelhecimento populacional e aumento 
    da sobrevida pós-infarto agudo do miocárdio.
    
    A classificação da IC baseia-se primariamente na fração de ejeção do ventrículo esquerdo (FEVE): 
    IC com FEVE reduzida (ICFEr, <40%), IC com FEVE levemente reduzida (ICFElr, 41-49%) e 
    IC com FEVE preservada (ICFEp, ≥50%). O diagnóstico requer a combinação de sintomas 
    (dispneia, ortopneia, dispneia paroxística noturna, fadiga), sinais (turgência jugular, 
    terceira bulha, crepitações pulmonares, edema periférico) e evidência objetiva de disfunção 
    cardíaca por ecocardiografia bidimensional com Doppler.
    
    Os biomarcadores peptídeos natriuréticos (BNP e NT-proBNP) têm papel fundamental no 
    diagnóstico e estratificação de risco. BNP maior que 100 pg/mL ou NT-proBNP maior que 
    300 pg/mL (em contexto agudo) possuem alta sensibilidade para IC descompensada. 
    O quadruplo terapêutico para ICFEr demonstrou redução de mortalidade em estudos 
    clínicos randomizados: inibidores da ECA ou sacubitril/valsartana (ARNI), betabloqueadores 
    (carvedilol, bisoprolol, metoprolol), antagonistas dos receptores mineralocorticoides 
    (espironolactona, eplerenona) e inibidores do cotransportador sódio-glicose tipo 2 (SGLT2i).""" * 8,
 
    """CAPÍTULO 3 — ENDOCRINOLOGIA: DIABETES MELLITUS E OBESIDADE
    
    O diabetes mellitus (DM) representa um grupo heterogêneo de distúrbios metabólicos 
    caracterizados pela hiperglicemia resultante de defeitos na secreção de insulina, na ação 
    insulínica ou em ambos. A prevalência global estimada é de 537 milhões de adultos, com 
    projeção de 643 milhões até 2030. O DM tipo 2 representa aproximadamente 90-95% de 
    todos os casos e resulta da combinação de resistência à insulina nos tecidos periféricos 
    (músculo esquelético, tecido adiposo e fígado) com disfunção progressiva das células 
    beta pancreáticas.
    
    O diagnóstico de DM é estabelecido por qualquer um dos critérios: glicemia de jejum 
    maior ou igual a 126 mg/dL em duas ocasiões distintas; glicemia de 2 horas no teste 
    de tolerância à glicose oral (TTGO com 75g) maior ou igual a 200 mg/dL; hemoglobina 
    glicada (HbA1c) maior ou igual a 6,5% em duas medidas; ou glicemia aleatória maior ou 
    igual a 200 mg/dL na presença de sintomas clássicos (poliúria, polidipsia, perda de peso).
    
    A metformina permanece como agente de primeira linha para DM tipo 2 na ausência de 
    contraindicações, com vasto histórico de segurança, eficácia comprovada e benefício 
    cardiovascular neutro ou favorável. Os inibidores SGLT2 (empagliflozina, dapagliflozina, 
    canagliflozina) e os agonistas do receptor GLP-1 (semaglutida, liraglutida, dulaglutida) 
    ganharam protagonismo pela combinação de controle glicêmico com benefícios cardiorrenal 
    independentes da glicemia. Em pacientes com DCV estabelecida ou alto risco cardiovascular, 
    essas classes são recomendadas independentemente do nível de HbA1c.""" * 7,
]
 
contexto_rag = "\n\n".join(CAPITULOS_MEDICOS)
 
tokens_rag = tokenizer(contexto_rag, return_tensors="pt", truncation=True, max_length=12000)
n_tokens   = tokens_rag["input_ids"].shape[1]
input_ids  = tokens_rag["input_ids"].to(DEVICE)
 
print(f"contexto RAG simulado: {len(contexto_rag):,} caracteres")
print(f"tokens após tokenização: {n_tokens:,}")
 
 
print("\n" + "=" * 60)
print("PASSO 3 — Geração SEM KV Cache (O Gargalo)")
print("=" * 60)
 
modelo_sem_flash.config.use_cache = False
resetar_pico()
 
print("gerando 100 tokens sem KV Cache...")
t0 = time.time()
 
with torch.no_grad():
    output_sem_cache = modelo_sem_flash.generate(
        input_ids,
        max_new_tokens=MAX_NOVOS_TOKENS,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )
 
tempo_sem_cache = time.time() - t0
vram_sem_cache  = pico_vram()
 
tokens_gerados = output_sem_cache[0][n_tokens:]
texto_gerado   = tokenizer.decode(tokens_gerados, skip_special_tokens=True)
 
print(f"\nresultado SEM cache:")
print(f"  tempo de geracao  : {tempo_sem_cache:.2f}s")
print(f"  pico VRAM         : {vram_sem_cache:.1f} MB")
print(f"  tokens/segundo    : {MAX_NOVOS_TOKENS / tempo_sem_cache:.1f}")
print(f"  texto gerado      : {texto_gerado[:150]}...")
 
 
print("\n" + "=" * 60)
print("PASSO 4 — Geração COM KV Cache + FlashAttention-2")
print("=" * 60)
 
del modelo_sem_flash
if DEVICE == "cuda":
    torch.cuda.empty_cache()
 
flash_disponivel = False
try:
    modelo_otimizado = AutoModelForCausalLM.from_pretrained(
        MODELO,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    flash_disponivel = True
    print("FlashAttention-2 ativado com sucesso")
except Exception as e:
    print(f"FlashAttention-2 indisponivel ({e}), usando atencao padrao com KV Cache")
    modelo_otimizado = AutoModelForCausalLM.from_pretrained(
        MODELO,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
 
modelo_otimizado.config.use_cache = True
resetar_pico()
 
print("gerando 100 tokens COM KV Cache...")
t0 = time.time()
 
with torch.no_grad():
    output_otimizado = modelo_otimizado.generate(
        input_ids,
        max_new_tokens=MAX_NOVOS_TOKENS,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
 
tempo_com_cache = time.time() - t0
vram_com_cache  = pico_vram()
 
tokens_gerados_opt = output_otimizado[0][n_tokens:]
texto_gerado_opt   = tokenizer.decode(tokens_gerados_opt, skip_special_tokens=True)
 
print(f"\nresultado COM KV Cache + FlashAttention:")
print(f"  tempo de geracao  : {tempo_com_cache:.2f}s")
print(f"  pico VRAM         : {vram_com_cache:.1f} MB")
print(f"  tokens/segundo    : {MAX_NOVOS_TOKENS / tempo_com_cache:.1f}")
print(f"  flash attention   : {'ativado' if flash_disponivel else 'fallback padrao'}")
print(f"  texto gerado      : {texto_gerado_opt[:150]}...")
 
 
print("\n" + "=" * 60)
print("RELATÓRIO DE BENCHMARK COMPARATIVO")
print("=" * 60)
 
speedup      = tempo_sem_cache / tempo_com_cache if tempo_com_cache > 0 else 0
reducao_vram = vram_sem_cache - vram_com_cache
 
print(f"""
  metrica                  sem otimizacao    com otimizacao
  -------                  --------------    --------------
  tempo de geracao (s)     {tempo_sem_cache:>14.2f}    {tempo_com_cache:>14.2f}
  pico VRAM (MB)           {vram_sem_cache:>14.1f}    {vram_com_cache:>14.1f}
  tokens/segundo           {MAX_NOVOS_TOKENS/tempo_sem_cache:>14.1f}    {MAX_NOVOS_TOKENS/tempo_com_cache:>14.1f}
 
  speedup total            : {speedup:.2f}x mais rapido
  reducao de VRAM          : {reducao_vram:.1f} MB
  flash attention          : {'ativado' if flash_disponivel else 'indisponivel (sem GPU Ampere+)'}
""")
 
if DEVICE != "cuda":
    print("AVISO: rodando em CPU — metricas de VRAM zeradas.")
    print("Para medicoes reais de VRAM, execute em Google Colab com GPU A100.")
 