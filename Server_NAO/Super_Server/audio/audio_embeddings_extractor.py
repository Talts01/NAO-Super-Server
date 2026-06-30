from pathlib import Path

import torch
import torchaudio
from tqdm import tqdm

class AudioEmbeddingsExtractor:
    """
    Classe per calcolare embeddings di file con il modello Wav2Vec2
    """
    def __init__(self, model_name="wav2vec2_base", device=None):
        """
        Inizializza l'estrattore di embeddings audio usando torchaudio
        
        Args:
            model_name: Nome del modello ("wav2vec2_base", "wav2vec2_large", "wav2vec2_large_lv60k")
            device: Device per il calcolo (cuda/cpu)
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Carica il modello pre-addestrato da torchaudio
        try:
            if model_name == "wav2vec2_base":
                bundle = torchaudio.pipelines.WAV2VEC2_BASE
            elif model_name == "wav2vec2_large":
                bundle = torchaudio.pipelines.WAV2VEC2_LARGE
            elif model_name == "wav2vec2_large_lv60k":
                bundle = torchaudio.pipelines.WAV2VEC2_LARGE_LV60K
            else:
                raise ValueError(f"Modello non supportato: {model_name}")
            
            # Ottieni il modello e il sample rate
            self.model = bundle.get_model().to(self.device)
            self.sample_rate = bundle.sample_rate
            
            # Modalità eval per inferenza
            self.model.eval()
            
            print(f"Modello {model_name} caricato su {self.device}")
            print(f"Sample rate del modello: {self.sample_rate} Hz")
            
        except Exception as e:
            print(f"Errore nel caricamento del modello: {e}")
    
    def load_audio(self, file_path):
        """
        Carica un file audio e lo preprocessa per wav2vec2
        
        Args:
            file_path: Percorso del file audio
        
        Returns:
            Tensore PyTorch dell'audio processato
        """
        try:
            # Carica con torchaudio
            waveform, sr = torchaudio.load(file_path)
            
            # Converti a mono se stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample se necessario
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            return waveform.squeeze(0)  # Rimuovi la dimensione del canale

        except FileNotFoundError:
            print(f"File non trovato: {file_path}")
        except RuntimeError as e:
            print(f"Errore di decodifica in {file_path}: {e}")
    
    def extract_embeddings(self, wav_tensor, pooling_method="mean", layer_index=-1):
        """
        Estrae embeddings da un waveform usando wav2vec2
        
        Args:
            wav_tensor: Tensore PyTorch dell'audio (1D)
            pooling_method: Metodo di pooling ("mean")
            layer_index: Indice del layer da cui estrarre features (-1 per l'ultimo)
        
        Returns:
            Embeddings come tensore PyTorch
        """
        if wav_tensor is None:
            return None
        
        # Aggiungi dimensione batch
        if wav_tensor.dim() == 1:
            wav_tensor = wav_tensor.unsqueeze(0)
        
        # Sposta su device
        wav_tensor = wav_tensor.to(self.device)
        
        with torch.inference_mode():
            # Estrai features dal modello wav2vec2
            # features è una lista di tensori, ogni tensore è l'output di un layer transformer
            features, _ = self.model.extract_features(wav_tensor)
            
            # Seleziona il layer desiderato
            feature = features[layer_index]  # Shape: (batch_dim, num_frame, hidden_dim)
            
            # Applica pooling per ottenere rappresentazione fissa
            if pooling_method == "mean":
                embedding = torch.mean(feature, dim=1)  # Media temporale
            else:
                raise ValueError(f"Metodo di pooling non supportato: {pooling_method}")

        # squeeze(0) rimuove la prima dimensione pari a 1 ([150, 768] i.e. rimuove la batch_dim)
        return embedding.cpu().squeeze(0)

    def save_embeddings(self, wav_tensor, file_path):
        """
        Salva gli embeddings (mantenendo info sul device)
        :param wav_tensor: Tensore PyTorch degli embeddings
        :param file_path: Percorso del file da salvare
        """
        torch.save(wav_tensor.cpu(), file_path)  # Sposta su CPU per salvare

    def process_and_save_embeddings_by_split(self, dataset_dir, embeddings_dir, pooling_method="mean", layer_index=-1):
        """
        Processa audio e salva embeddings usando PyTorch
        """
        dataset_path = Path(dataset_dir)
        embeddings_path = Path(embeddings_dir)

        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset {dataset_path} non esistente")

        if not embeddings_path.exists():
            raise FileNotFoundError(f"Embeddings {embeddings_path} non esistente")

        splits = ['train', 'test', 'validation']

        for split in splits:
            split_path = dataset_path / split

            # File per questo split
            audio_files = list(split_path.rglob('*.wav'))
            pg_bar = tqdm(audio_files,
                        desc=f"Processando {split} split",
                        ncols=120,
                        unit="file")
            processed = 0
            errors = 0

            # Progress bar per ogni split
            for audio_file in pg_bar:
                try:
                    pg_bar.set_postfix({
                        'Current': audio_file.name[:20] + '...' if len(audio_file.name) > 20 else audio_file.name,
                        'Processed': processed,
                        'Errors': errors
                    })

                    # Carica audio con torchaudio
                    waveform = self.load_audio(audio_file)

                    # Calcola embedding
                    embeddings = self.extract_embeddings(waveform, pooling_method, layer_index)

                    # Path per salvare
                    relative_path = audio_file.relative_to(dataset_path)
                    embedding_file = embeddings_path / relative_path.with_suffix('.pt')

                    # Crea directory
                    embedding_file.parent.mkdir(parents=True, exist_ok=True)

                    # Salva embedding (mantiene info su device)
                    self.save_embeddings(embeddings, embedding_file)  # Sposta su CPU per salvare
                    processed += 1

                except Exception as e:
                    errors += 1
                    tqdm.write(f"Errore con {audio_file}: {e}")  # Stampa senza rompere la barra

    def get_model_info(self):
        """
        Restituisce informazioni sul modello caricato
        """
        num_layers = len(list(self.model.encoder.transformer.layers))
        
        # Estrai un piccolo campione per determinare le dimensioni
        dummy_input = torch.randn(1, self.sample_rate).to(self.device)  # 1 secondo
        with torch.inference_mode():
            features, _ = self.model.extract_features(dummy_input)
        
        info = {
            "num_layers": num_layers,
            "output_dim": features[-1].shape[-1],
            "sample_rate": self.sample_rate,
            "device": str(self.device)
        }
        
        return info

def load_embeddings_batch_torch(embeddings_root, split='train', device='cpu'):
    """
    Carica embeddings in batch
    """
    embeddings = []
    labels = []

    split_path = Path(embeddings_root) / split

    # Carica embeddings per ogni classe
    for class_dir in ['dog', 'ambient']:
        class_path = split_path / class_dir
        label = 0 if class_dir == 'ambient' else 1

        print(f"Caricamento file da {split} per {class_dir}")
        for embedding_file in class_path.glob('*.pt'):
            embedding = torch.load(embedding_file, map_location=device)
            embeddings.append(embedding)
            labels.append(label)

    return torch.stack(embeddings), torch.tensor(labels)

def visualize_embeddings(embeddings, labels=None, method="tsne"):
    """
    Visualizza embeddings in 2D usando t-SNE o PCA
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings) - 1))
    else:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2)

    if len(embeddings) < 2:
        print("Servono almeno 2 embeddings per la visualizzazione")
        return

    embeddings_2d = reducer.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    if labels is not None:
        unique_labels = np.unique(labels)
        cmap = plt.get_cmap("tab10")
        colors = cmap(np.linspace(0, 1, len(unique_labels)))

        for label, color in zip(unique_labels, colors):
            mask = labels == label
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                        c=[color], label=label, alpha=0.7)
        plt.legend()
    else:
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.7)

    plt.title(f"Audio Embeddings Visualization ({method.upper()})")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True, alpha=0.3)
    plt.show()
