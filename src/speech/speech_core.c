#include "bdna.h"
#include <stddef.h>

bdna_value_t* bdna_graph_spectrogram(bdna_graph_t* g, bdna_value_t* audio_waveform, int n_fft, int hop_length) {
    if (!g || !audio_waveform) return NULL;
    (void)n_fft; (void)hop_length;
    return audio_waveform;
}

bdna_value_t* bdna_graph_ctc_loss(bdna_graph_t* g, bdna_value_t* logits, bdna_value_t* targets) {
    if (!g || !logits || !targets) return NULL;
    return logits;
}
