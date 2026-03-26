import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
import joblib


PASTA_FICHEIROS="ficheiros"
os.makedirs(PASTA_FICHEIROS, exist_ok=True)

MODEL_PATH = "app/modelo_risco.pkl"  


def processar_dados_p(idade, sexo, ficheiro_dat, ficheiro_hea):
    if not idade or not sexo:
        return{"erro": "Erro: idade ou sexo em falta."}
    
    if not ficheiro_dat or not ficheiro_hea:
        return{"erro": "Erro: tens de enviar os dois ficheiros."}
    
    if ficheiro_dat.filename == "" or ficheiro_hea.filename == "":
        return {"erro": "Erro: seleciona os dois ficheiros."}
    
    nome_dat, ext_dat = os.path.splitext(ficheiro_dat.filename)
    nome_hea, ext_hea = os.path.splitext(ficheiro_hea.filename)

    if ext_dat.lower() != ".dat" or ext_hea.lower() !=".hea":
        return{"erro": "Erro: os ficheiros têm de ser .dat e .hea."}
    
    if nome_dat != nome_hea:
        return{"erro": "Erro: os ficheiros têm de ter o mesmo nome base."}
    
    caminho_dat = os.path.join(PASTA_FICHEIROS, ficheiro_dat.filename)
    caminho_hea = os.path.join(PASTA_FICHEIROS, ficheiro_hea.filename)


    ficheiro_dat.save(caminho_dat)
    ficheiro_hea.save(caminho_hea)

    idade = int(idade)
    sexo = int(sexo)  

    return {
        "idade": int(idade),
        "sexo": int(sexo),
        "nome_registo": nome_dat,
        "caminho_base": os.path.join(PASTA_FICHEIROS, nome_dat)
        }


def ler_registo_ecg(caminho_base):
    try:
        registo = wfdb.rdrecord(caminho_base)

        sinal = registo.p_signal
        fs = registo.fs

        return {
            "sinal": sinal,
            "fs": fs
        }

    except Exception as e:
        return {"erro": f"Erro ao ler o ECG: {str(e)}"}



def escolher_derivacao(sinal):
    """
    Usa a primeira coluna do ECG.
    Ex: se tiver várias derivações, usa a primeira.
    """
    if len(sinal.shape) == 1:
        return sinal

    return sinal[:, 0]



def filtrar_ecg(ecg, fs, lowcut=0.5, highcut=40):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(2, [low, high], btype="band")
    ecg_filtrado = filtfilt(b, a, ecg)

    return ecg_filtrado



def detetar_picos_r(ecg_filtrado, fs):
    # distância mínima entre batimentos (~0.3s)
    distancia_minima = int(0.3 * fs)

    # threshold simples com base no desvio padrão
    threshold = np.mean(ecg_filtrado) + 0.5 * np.std(ecg_filtrado)

    picos, _ = find_peaks(ecg_filtrado, distance=distancia_minima, height=threshold)

    return picos


def extrair_features(ecg, fs):
    ecg_filtrado = filtrar_ecg(ecg, fs)
    picos_r = detetar_picos_r(ecg_filtrado, fs)

    if len(picos_r) < 3:
        return {"erro": "ECG inválido: não foi possível detetar batimentos suficientes."}

    # intervalos RR em segundos
    rr_intervals = np.diff(picos_r) / fs

    if len(rr_intervals) == 0:
        return {"erro": "ECG inválido: não foi possível calcular intervalos RR."}

    # frequência cardíaca (bpm)
    hr = 60 / rr_intervals

    if len(hr) == 0:
        return {"erro": "ECG inválido: não foi possível calcular frequência cardíaca."}

    # FEATURES
    fc_media = np.mean(hr)
    fc_percentil95 = np.percentile(hr, 95)

    sdnn_ms = np.std(rr_intervals) * 1000
    rmssd_ms = np.sqrt(np.mean(np.diff(rr_intervals) ** 2)) * 1000

    return {
        "fc_media": round(fc_media, 2),
        "fc_percentil95": round(fc_percentil95, 2),
        "sdnn_ms": round(sdnn_ms, 2),
        "rmssd_ms": round(rmssd_ms, 2)
    }



def preparar_input_modelo(idade, sexo, features):
    vetor = np.array([[
        idade,
        sexo,
        features["fc_media"],
        features["fc_percentil95"],
        features["sdnn_ms"],
        features["rmssd_ms"]
    ]])

    return vetor


def prever_risco(vetor):
    try:
        modelo = joblib.load(MODEL_PATH)

        probabilidade = float(modelo.predict_proba(vetor)[0][1])
        risco = round(probabilidade * 100, 2)

        # classificação em 3 níveis
        if risco < 40:
            previsao = 0
            categoria = "Baixo risco"
        elif risco < 70:
            previsao = 2
            categoria = "Risco intermédio"
        else:
            previsao = 1
            categoria = "Alto risco"

        return {
            "previsao": previsao,
            "probabilidade": probabilidade,
            "risco": risco,
            "categoria": categoria
        }

    except Exception as e:
        return {"erro": f"Erro ao usar o modelo: {str(e)}"}

def processar_ecg_completo(idade, sexo, ficheiro_dat, ficheiro_hea):
    # 1. validar e guardar uploads
    upload = processar_dados_p(idade, sexo, ficheiro_dat, ficheiro_hea)
    if "erro" in upload:
        return upload

   
    leitura = ler_registo_ecg(upload["caminho_base"])
    if "erro" in leitura:
        return leitura

    
    ecg = escolher_derivacao(leitura["sinal"])
    fs = leitura["fs"]

    
    features = extrair_features(ecg, fs)
    if "erro" in features:
        return features

    
    vetor = preparar_input_modelo(upload["idade"], upload["sexo"], features)

    
    predicao = prever_risco(vetor)
    if "erro" in predicao:
        return predicao

    return {
    "mensagem": f"Análise concluída com sucesso para o registo {upload['nome_registo']}.",
    "previsao": predicao["previsao"],
    "probabilidade": predicao["probabilidade"],
    "risco": predicao["risco"],
    "categoria": predicao["categoria"],
    "features": features
    }  