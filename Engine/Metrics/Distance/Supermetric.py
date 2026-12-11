import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
from scipy.spatial.distance import hamming, cosine
from scipy.stats import wasserstein_distance, entropy
from sklearn.metrics import jaccard_score, mean_squared_error
from Engine.Exception.MetricsException import JaccardDistanceError


class Supermetric :
    """
    Classe para calcular métricas de similaridade entre datasets real e sintético.
    Retorna distâncias (valores menores = mais similares).
    """

    def __init__(self):
        pass

    def _calcular_rmse(self, real, sintetico):
        """Calcula o RMSE entre datasets."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
        
            colunas_numericas = real.select_dtypes(include=[np.number]).columns
            if len(colunas_numericas) == 0:
                return 0.0
            # Alinhar os DataFrames antes de calcular o RMSE
            real_aligned = real[colunas_numericas].reset_index(drop=True)
            sintetico_aligned = sintetico[colunas_numericas].reset_index(drop=True)

            # Garantir que ambos tenham o mesmo número de linhas para a comparação
            min_rows = min(len(real_aligned), len(sintetico_aligned))
            return np.sqrt(mean_squared_error(real_aligned.iloc[:min_rows], sintetico_aligned.iloc[:min_rows]))
        except Exception as e:
            print(f"Erro no RMSE: {e}") # Para depuração
            return 1.0

    def _calcular_hamming(self, real, sintetico):
        """Calcula a distância de Hamming média."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
        
            # Identificar colunas binárias ou categóricas
            colunas_categoricas = real.select_dtypes(include=['category', 'object']).columns
            colunas_binarias_numericas = real.select_dtypes(include=[np.number]).columns[
                real.select_dtypes(include=[np.number]).apply(lambda x: x.dropna().isin([0, 1]).all()).values
            ]

            colunas_para_hamming = list(colunas_categoricas) + list(colunas_binarias_numericas)

            if len(colunas_para_hamming) == 0:
                return 0.0

            distancias = []
            min_len = min(len(real), len(sintetico))

            for col in colunas_para_hamming:
                try:
                    # Converter para strings e codificar para usar Hamming
                    real_col = real[col].iloc[:min_len].astype(str).factorize()[0]
                    sint_col = sintetico[col].iloc[:min_len].astype(str).factorize()[0]

                    dist = hamming(real_col, sint_col)
                    distancias.append(dist)
                except Exception as e:
                    print(f"Erro Hamming para coluna {col}: {e}") # Para depuração
                    distancias.append(1.0)
            return np.mean(distancias) if distancias else 1.0
        except Exception as e:
            print(f"Erro geral no Hamming: {e}") # Para depuração
            return 1.0

    def _calcular_cosseno(self, real, sintetico):
        """Calcula a distância do cosseno média."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
        
            colunas_numericas = real.select_dtypes(include=[np.number]).columns
            if len(colunas_numericas) == 0:
                return 1.0

            n_registros = min(len(real), len(sintetico))
            real_sample = real[colunas_numericas].iloc[:n_registros].values
            sint_sample = sintetico[colunas_numericas].iloc[:n_registros].values

            distancias = []
            for i in range(n_registros):
                try:
                    # Verifica se o vetor é zero para evitar NaN
                    if np.linalg.norm(real_sample[i]) == 0 and np.linalg.norm(sint_sample[i]) == 0:
                        dist = 0.0  # Se ambos são zero, são idênticos
                    elif np.linalg.norm(real_sample[i]) == 0 or np.linalg.norm(sint_sample[i]) == 0:
                        dist = 1.0  # Um é zero e o outro não, máxima distância
                    else:
                        dist = cosine(real_sample[i], sint_sample[i])
                        if np.isnan(dist):  # Lidar com NaNs
                            dist = 1.0
                    distancias.append(dist)
                except Exception as e:
                    print(f"Erro Cosseno para linha {i}: {e}") # Para depuração
                    distancias.append(1.0)

            return np.mean(distancias) if distancias else 1.0
        except Exception as e:
            print(f"Erro geral no Cosseno: {e}") # Para depuração
            return 1.0
    def get_jaccard_distance(self,first_distribution, second_distribution):
        """
        Calculate the Jaccard Distance between two binary distributions.

        Args:
            first_distribution (numpy.ndarray): First binary distribution as an array of 0s and 1s.
            second_distribution (numpy.ndarray): Second binary distribution as an array of 0s and 1s.

        Returns:
            float: The Jaccard Distance as a floating-point number (normalized to [0, 1]).

        Raises:
            JaccardDistanceError: If inputs are not binary or have different lengths.
        """
        try:

            # Calculate intersection and union
            intersection = np.sum(np.logical_and(first_distribution, second_distribution))
            union = np.sum(np.logical_or(first_distribution, second_distribution))
            
            # Avoid division by zero (if both vectors are all zeros)
            if union == 0:
                return 0.0
            
            # Jaccard Similarity = intersection / union
            # Jaccard Distance = 1 - Jaccard Similarity
            jaccard_similarity = intersection / union
            jaccard_distance = 1.0 - jaccard_similarity
            
            return float(jaccard_distance)

        except JaccardDistanceError as e:
            return f"Jaccard Distance Error: {e}"


    def _calcular_jaccard(self, first_distribution, second_distribution):
        try:
            """Calcula a distância de Jaccard média para colunas binarizadas."""
            if not (isinstance(first_distribution, np.ndarray) or not isinstance(second_distribution, np.ndarray)):
                raise JaccardDistanceError("Inputs must be numpy arrays")

            if first_distribution.shape != second_distribution.shape:
                raise JaccardDistanceError("Inputs must have the same shape")
            total_distance = 0.0
            for point1, point2 in zip(first_distribution, second_distribution):
                total_distance += self.get_jaccard_distance(point1, point2)

            # Normalize by the number of samples
            mean_distance = total_distance / len(first_distribution) if len(first_distribution) > 0 else 0.0
 
            return float(mean_distance)
        except JaccardDistanceError as e:
            return f"Jaccard Distance Error: {e}"


    def _get_binary_data(self, df):
        """Converte um dataframe para um formato binário para FCO e FDS."""
        # Seleciona colunas que são numéricas (incluindo binárias) ou categóricas
        relevant_cols = df.select_dtypes(include=['number', 'category', 'object']).columns

        # Cria uma cópia para evitar SettingWithCopyWarning
        df_processed = df[relevant_cols].copy()

        # Binariza colunas numéricas (não binárias) pela mediana
        for col in df_processed.select_dtypes(include=['number']).columns:
            if not df_processed[col].dropna().isin([0, 1]).all():
                median_val = df_processed[col].median()
                df_processed[col] = (df_processed[col] > median_val).astype(int)

        # One-hot encode colunas categóricas/object
        df_processed = pd.get_dummies(df_processed,
                                      columns=df_processed.select_dtypes(include=['category', 'object']).columns)

        return df_processed.astype(int)

    def _calcular_fco(self, real, sintetico):
        """Calcula distância de co-ocorrência para dados BINÁRIOS (FCM)."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
        

            real_bin_df = self._get_binary_data(real)
            sint_bin_df = self._get_binary_data(sintetico)

            # Alinha as colunas para garantir que ambas as matrizes tenham a mesma forma
            common_cols = real_bin_df.columns.intersection(sint_bin_df.columns)
            if len(common_cols) < 2:
                return 1.0

            real_bin = real_bin_df[common_cols].values
            sint_bin = sint_bin_df[common_cols].values

            n_amostras = min(5000, len(real_bin), len(sint_bin))
            if n_amostras == 0:
                return 1.0

            idx_real = np.random.choice(len(real_bin), n_amostras, replace=False)
            idx_sint = np.random.choice(len(sint_bin), n_amostras, replace=False)

            real_sample = real_bin[idx_real]
            sint_sample = sint_bin[idx_sint]

            fcm_real = np.dot(real_sample.T, real_sample) / n_amostras
            fcm_sint = np.dot(sint_sample.T, sint_sample) / n_amostras

            if np.linalg.norm(fcm_real.flatten()) == 0 and np.linalg.norm(fcm_sint.flatten()) == 0:
                return 0.0

            distancia = cosine(fcm_real.flatten(), fcm_sint.flatten())
            return distancia if not np.isnan(distancia) else 1.0

        except Exception as e:
            print(f"Erro no FCO: {e}") # Para depuração
            return 1.0

    def _calcular_fds(self, real, sintetico):
        """Calcula distância de distribuição para dados BINÁRIOS (JS divergence)."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
            real_bin_df = self._get_binary_data(real)
            sint_bin_df = self._get_binary_data(sintetico)

            common_cols = real_bin_df.columns.intersection(sint_bin_df.columns)
            if len(common_cols) == 0:
                return 1.0

            real_bin = real_bin_df[common_cols].values
            sint_bin = sint_bin_df[common_cols].values

            n_amostras = min(5000, len(real_bin), len(sint_bin))
            if n_amostras == 0:
                return 1.0

            idx_real = np.random.choice(len(real_bin), n_amostras, replace=False)
            idx_sint = np.random.choice(len(sint_bin), n_amostras, replace=False)

            real_sample = real_bin[idx_real]
            sint_sample = sint_bin[idx_sint]

            epsilon = 1e-9
            distancias = []

            for i in range(real_sample.shape[1]):
                try:
                    p_counts = np.bincount(real_sample[:, i], minlength=2) + epsilon
                    q_counts = np.bincount(sint_sample[:, i], minlength=2) + epsilon

                    p_probs = p_counts / np.sum(p_counts)
                    q_probs = q_counts / np.sum(q_counts)

                    m = 0.5 * (p_probs + q_probs)
                    js_divergence = 0.5 * (entropy(p_probs, m) + entropy(q_probs, m))
                    distancias.append(js_divergence)

                except Exception:
                    print("ERRO FDS")
                    distancias.append(1.0)

            return np.mean(distancias) if distancias else 1.0

        except Exception as e:
            print(f"Erro no FDS: {e}") # Para depuração
            return 1.0

    def _calcular_wasserstein(self, real, sintetico):
        """Calcula a distância de Wasserstein."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
            
            common_cols = real.columns.intersection(sintetico.columns)
            distancias = []
            min_len = min(len(real), len(sintetico))

            for col in common_cols:
                try:
                    p_values = real[col].iloc[:min_len].dropna()
                    q_values = sintetico[col].iloc[:min_len].dropna()

                    if pd.api.types.is_numeric_dtype(p_values) and pd.api.types.is_numeric_dtype(q_values):
                        distancia = wasserstein_distance(p_values, q_values)
                        distancias.append(distancia)
                    elif pd.api.types.is_categorical_dtype(p_values) or pd.api.types.is_object_dtype(p_values):
                        p_codes = p_values.astype('category').cat.codes
                        q_codes = q_values.astype('category').cat.codes
                        distancia = wasserstein_distance(p_codes, q_codes)
                        distancias.append(distancia)
                except Exception:
                    distancias.append(1.0)

            return np.mean(distancias) if distancias else 1.0

        except Exception as e:
            print(f"Erro no Wasserstein: {e}") # Para depuração
            return 1.0

    def _calcular_hellinger(self, real, sintetico):
        """Calcula a distância de Hellinger ao quadrado."""
        try:
            if not hasattr(real, 'columns'):
                real = pd.DataFrame(real)
            if not hasattr(sintetico, 'columns'):
                sintetico = pd.DataFrame(sintetico)
        
            common_cols = real.columns.intersection(sintetico.columns)
            distancias = []
            min_len = min(len(real), len(sintetico))
            
            for col in common_cols:
                try:
                    p_values = real[col].iloc[:min_len].dropna()
                    q_values = sintetico[col].iloc[:min_len].dropna()

                    if pd.api.types.is_numeric_dtype(p_values) and pd.api.types.is_numeric_dtype(q_values):
                        # Para dados contínuos, discretizar em bins
                        all_values = pd.concat([p_values, q_values])
                        bins = np.histogram_bin_edges(all_values, bins='auto')
                        p_hist = np.histogram(p_values, bins=bins, density=True)[0]
                        q_hist = np.histogram(q_values, bins=bins, density=True)[0]
                    elif pd.api.types.is_categorical_dtype(p_values) or pd.api.types.is_object_dtype(p_values):
                        # Para dados categóricos, usar contagens de frequência
                        all_cats = pd.concat([p_values, q_values]).astype('category').cat.categories
                        p_hist = p_values.astype('category').cat.reorder_categories(all_cats).value_counts(
                            normalize=True, sort=False).values
                        q_hist = q_values.astype('category').cat.reorder_categories(all_cats).value_counts(
                            normalize=True, sort=False).values
                    else:
                        continue

                    h_squared = 0.5 * np.sum((np.sqrt(p_hist) - np.sqrt(q_hist)) ** 2)
                    distancias.append(h_squared)

                except Exception:
                    distancias.append(1.0)

            return np.mean(distancias) if distancias else 1.0

        except Exception as e:
            print(f"Erro no Hellinger: {e}") # Para depuração
            return 1.0

    def get_metric(self, real, sintetico):
        """Calcula todas as métricas e retorna um dicionário com os resultados."""

        metricas = {
            'grupo_a': {
                'rmse': self._calcular_rmse(real, sintetico),
                'hamming': self._calcular_hamming(real, sintetico),
                'cosseno': self._calcular_cosseno(real, sintetico)
            },
            'grupo_b': {
                'jaccard': self._calcular_jaccard(real, sintetico)
            },
            'grupo_c': {
                'fco': self._calcular_fco(real, sintetico),
                'fds': self._calcular_fds(real, sintetico)
            },
            'grupo_d': {
                'wasserstein': self._calcular_wasserstein(real, sintetico),
                'hellinger': self._calcular_hellinger(real, sintetico)
            }
        }

        # Calcula a média das métricas dentro de cada grupo
        media_grupo_a = np.mean(list(metricas['grupo_a'].values()))
        media_grupo_b = np.mean(list(metricas['grupo_b'].values()))
        media_grupo_c = np.mean(list(metricas['grupo_c'].values()))
        media_grupo_d = np.mean(list(metricas['grupo_d'].values()))

        # Calcula a média geral a partir das médias dos grupos
        metricas['media_geral'] = np.mean([media_grupo_a, media_grupo_b, media_grupo_c, media_grupo_d])

        return metricas

    def gerar_relatorio_detalhado(self, real, sintetico, nome_dataset="dataset"):
        """Gera um relatório detalhado com todas as métricas."""

        metricas = self.calcular_todas_metricas(real, sintetico)

        relatorio = {
            'dataset': nome_dataset,
            'timestamp': datetime.now().isoformat(),
            'timestamp_formatado': datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            'dimensoes': {
                'real': real.shape,
                'sintetico': sintetico.shape
            },
            'metricas': {
                'grupo_a': metricas['grupo_a'],
                'grupo_b': metricas['grupo_b'],
                'grupo_c': metricas['grupo_c'],
                'grupo_d': metricas['grupo_d'],
                'media_geral': metricas['media_geral']
            },
            'interpretacao': {
                'rmse': 'Root Mean Square Error (0 = idêntico, menor = melhor)',
                'hamming': 'Distância de Hamming (0 = idêntico, menor = melhor)',
                'cosseno': 'Distância de Cosseno (0 = idêntico/similar, 1 = ortogonal/sem relação, 2 = oposto/dissimilar, menor = melhor)',
                'jaccard': 'Distância de Jaccard (0 = idêntico, menor = melhor)',
                'fco': 'Feature Co-occurrence Distance (0 = idêntico, menor = melhor)',
                'fds': 'Feature Distribution Similarity (JS-Divergence, 0 = idêntico, menor = melhor)',
                'wasserstein': 'Distância de Wasserstein (0 = idêntico, menor = melhor)',
                'hellinger': 'Distância de Hellinger² (0 = idêntico, menor = melhor)'
            }
        }

        return relatorio
def get_metric(self, real, sintetico):
        """Gera um relatório detalhado com todas as métricas."""

        metricas = self.calcular_todas_metricas(real, sintetico)

        relatorio = {
            'dataset': nome_dataset,
            'timestamp': datetime.now().isoformat(),
            'timestamp_formatado': datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            'dimensoes': {
                'real': real.shape,
                'sintetico': sintetico.shape
            },
            'metricas': {
                'grupo_a': metricas['grupo_a'],
                'grupo_b': metricas['grupo_b'],
                'grupo_c': metricas['grupo_c'],
                'grupo_d': metricas['grupo_d'],
                'media_geral': metricas['media_geral']
            },
            'interpretacao': {
                'rmse': 'Root Mean Square Error (0 = idêntico, menor = melhor)',
                'hamming': 'Distância de Hamming (0 = idêntico, menor = melhor)',
                'cosseno': 'Distância de Cosseno (0 = idêntico/similar, 1 = ortogonal/sem relação, 2 = oposto/dissimilar, menor = melhor)',
                'jaccard': 'Distância de Jaccard (0 = idêntico, menor = melhor)',
                'fco': 'Feature Co-occurrence Distance (0 = idêntico, menor = melhor)',
                'fds': 'Feature Distribution Similarity (JS-Divergence, 0 = idêntico, menor = melhor)',
                'wasserstein': 'Distância de Wasserstein (0 = idêntico, menor = melhor)',
                'hellinger': 'Distância de Hellinger² (0 = idêntico, menor = melhor)'
            }
        }

        return relatorio


def carregar_datasets(pasta_base):
    """Carrega todos os datasets da estrutura de pastas especificada."""
    datasets_reais = []
    datasets_sinteticos = []
    nomes_datasets = []

    pasta_real = os.path.join(pasta_base, 'data', 'real')
    pasta_synthetic = os.path.join(pasta_base, 'data', 'synthetic')

    print(f"Procurando dados em: {pasta_real}")
    print(f"Procurando dados em: {pasta_synthetic}")

    if not os.path.exists(pasta_real):
        raise ValueError(f"Pasta de dados reais não encontrada: {pasta_real}")
    if not os.path.exists(pasta_synthetic):
        raise ValueError(f"Pasta de dados sintéticos não encontrada: {pasta_synthetic}")

    arquivos_real = [f for f in os.listdir(pasta_real) if f.endswith('.csv')]
    print(f"Arquivos encontrados na pasta real: {arquivos_real}")

    for arquivo_real in arquivos_real:
        nome_base = arquivo_real.replace('.csv', '')
        caminho_real = os.path.join(pasta_real, arquivo_real)
        caminho_sintetico = os.path.join(pasta_synthetic, arquivo_real)

        print(f"Tentando carregar: {caminho_real}")
        print(f"Tentando carregar: {caminho_sintetico}")

        if os.path.exists(caminho_sintetico):
            try:
                real_df = pd.read_csv(caminho_real)
                sint_df = pd.read_csv(caminho_sintetico)

                # Garantir que as colunas tenham os mesmos tipos de dados
                for col in real_df.columns:
                    if col in sint_df.columns:
                        sint_df[col] = sint_df[col].astype(real_df[col].dtype)

                datasets_reais.append(real_df)
                datasets_sinteticos.append(sint_df)
                nomes_datasets.append(nome_base)
                print(f"✓ Dataset carregado: {nome_base}")
                print(f"  Real: {real_df.shape}, Sintético: {sint_df.shape}")
            except Exception as e:
                print(f"✗ Erro ao carregar {arquivo_real}: {e}")
        else:
            print(f"✗ Arquivo sintético não encontrado: {caminho_sintetico}")

    return datasets_reais, datasets_sinteticos, nomes_datasets


def salvar_resultados_json(relatorio, nome_arquivo=None):
    """Salva os resultados em formato JSON na pasta output."""
    pasta_output = "output"
    if not os.path.exists(pasta_output):
        os.makedirs(pasta_output)
        print(f"✓ Pasta '{pasta_output}' criada")

    if nome_arquivo is None:
        agora = datetime.now()
        timestamp = agora.strftime("%d_%m_%Y_%H_%M")
        nome_arquivo = f"resultados_similaridade_{timestamp}.json"

    caminho_arquivo = os.path.join(pasta_output, nome_arquivo)
    with open(caminho_arquivo, 'w', encoding='utf-8') as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False)

    print(f"✓ Resultados salvos em: {caminho_arquivo}")
    return caminho_arquivo


def main():
    """Função principal para executar a análise de similaridade."""
    print("=" * 60)
    print("ANÁLISE DE SIMILARIDADE ENTRE DATASETS")
    print("=" * 60)

    try:
        pasta_base = os.path.dirname(os.path.abspath(__file__))
        datasets_reais, datasets_sinteticos, nomes_datasets = carregar_datasets(pasta_base)

        if not datasets_reais:
            print("❌ Nenhum dataset encontrado para análise!")
            return

        print(f"\n📊 Datasets carregados: {nomes_datasets}")
        metricas_calc = Supermetric()
        resultados_completos = {}

        for i, nome_dataset in enumerate(nomes_datasets):
            print(f"\n🧮 Calculando métricas para: {nome_dataset}")
            real = datasets_reais[i]
            sintetico = datasets_sinteticos[i]

            relatorio = metricas_calc.gerar_relatorio_detalhado(real, sintetico, nome_dataset)
            resultados_completos[nome_dataset] = relatorio

            metricas = relatorio['metricas']
            print(f"  Média Geral: {metricas['media_geral']:.4f}")

        relatorio_consolidado = {
            'timestamp': datetime.now().isoformat(),
            'timestamp_formatado': datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            'total_datasets': len(nomes_datasets),
            'datasets_analisados': nomes_datasets,
            'resultados_individualizados': resultados_completos
        }

        medias_gerais = [res['metricas']['media_geral'] for res in resultados_completos.values()]
        if medias_gerais:
            relatorio_consolidado['media_geral_consolidada'] = np.mean(medias_gerais)
            relatorio_consolidado['std_geral_consolidada'] = np.std(medias_gerais)
        else:
            relatorio_consolidado['media_geral_consolidada'] = 0
            relatorio_consolidado['std_geral_consolidada'] = 0

        caminho_arquivo = salvar_resultados_json(relatorio_consolidado)

        print("\n" + "=" * 60)
        print("RELATÓRIO FINAL")
        print("=" * 60)
        print(f"\n📈 RESULTADOS CONSOLIDADOS:")
        print(f"Média Geral Consolidada: {relatorio_consolidado['media_geral_consolidada']:.4f}")
        print(f"Desvio Padrão: {relatorio_consolidado['std_geral_consolidada']:.4f}")
        print(f"\n🔍 DETALHES POR DATASET:")

        for nome_dataset, resultado in resultados_completos.items():
            media_geral = resultado['metricas']['media_geral']
            if media_geral < 0.1:
                similaridade = "EXCELENTE"
            elif media_geral < 0.3:
                similaridade = "BOA"
            elif media_geral < 0.5:
                similaridade = "MODERADA"
            else:
                similaridade = "BAIXA"
            print(f"  {nome_dataset:<15}: {media_geral:.4f} ({similaridade})")

        print(f"\n💾 Relatório completo salvo em: {caminho_arquivo}")

    except Exception as e:
        # Bloco corrigido para não ficar vazio
        print(f"❌ Erro na execução: {e}")


if __name__ == "__main__":
    main()
