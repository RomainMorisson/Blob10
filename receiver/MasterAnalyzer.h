/*
  MasterAnalyzer.h — Coeur du "Mode Master".

  Principe : pas de separation de source. On analyse le bus stereo tel
  quel et on en tire une image spatiale approximative :

    1. FFT separee sur L et R (magnitude seule)
    2. pour chaque bande de frequence, le PAN se lit dans le rapport
       d'energie L/R a cette bande precise
    3. segmentation en clusters : une rupture se produit soit sur un creux
       d'energie soutenu, SOIT sur un saut de pan soutenu — donc deux sons
       qui partagent la meme zone de frequence mais un pan different (deux
       guitares, une a gauche une a droite) donnent deux blobs, pas un
    4. hysteresis (seuil d'entree plus haut que le seuil de maintien) pour
       qu'un son pile au seuil ne fasse pas clignoter son cluster
    5. naissance progressive : un candidat doit se confirmer plusieurs
       frames de suite avant de devenir un blob visible (filtre les
       impulsions parasites d'une frame)
    6. mort progressive : un blob qui disparait s'eteint sur une poignee
       de frames au lieu de disparaitre d'un coup

  Honnetete technique : le pan par bande est une approximation solide
  (rapport de magnitude), mais ce n'est PAS une separation de source —
  deux instruments qui partagent exactement la meme bande de frequence
  ET le meme pan fusionneront en un seul blob. C'est un outil de LECTURE
  du mix, pas un desassembleur.
*/
#pragma once
#include <juce_dsp/juce_dsp.h>
#include "ReceiverProcessor.h"
#include "../common/GibsonShared.h"

namespace gibson
{

struct MasterBlob
{
    bool  active = false;
    int   id     = -1;      // identite stable d'une frame a l'autre
    float pan    = 0.0f;
    float centroid = 0.5f;  // 0..1 sur l'axe frequentiel
    float spread   = 0.15f;
    float level    = 0.0f;  // 0..1, proxy RMS de la zone
    float width    = 1.0f;  // approx (pas de phase disponible en magnitude seule)
    juce::Colour colour;
    std::array<float, kNumBands> spectrum {};
};

class MasterAnalyzer
{
public:
    static constexpr int maxBlobs = 7;

    void prepare (double sampleRate)
    {
        currentSampleRate = sampleRate;
        ringL.assign ((size_t) fftSize, 0.0f);
        ringR.assign ((size_t) fftSize, 0.0f);
        ringPos = 0; ringFilled = false;
        rebuildBandMap();
        for (auto& b : blobs) b = {};
        for (auto& f : framesSinceSeen) f = 0;
        pending.clear();
        nextId = 0;
    }

    /** A appeler depuis un Timer du thread message (~20-30 Hz). */
    void update (ReceiverProcessor& proc)
    {
        drainFifo (proc);
        if (! ringFilled) return;
        analyseSpectrum();
        clusterAndTrack();
    }

    const std::array<MasterBlob, maxBlobs>& getBlobs() const { return blobs; }

private:
    static constexpr int fftOrder = 11;
    static constexpr int fftSize  = 1 << fftOrder;

    //-- Reglages de la segmentation (tous relatifs au niveau de la frame,
    //   donc valables aussi bien sur un passage calme qu'un passage fort)
    static constexpr float onFrac        = 0.32f;  // seuil d'ENTREE (relatif au pic de la frame)
    static constexpr float offFrac       = 0.18f;  // seuil de MAINTIEN (hysteresis)
    static constexpr float noiseFloorAbs = 0.05f;  // plancher absolu, silence total
    static constexpr int   gapTol        = 2;       // creux d'energie brefs, ponts
    static constexpr float panBreakTol   = 0.42f;   // saut de pan qui declenche une rupture
    static constexpr int   panBridge     = 1;       // bandes de tolerance avant de confirmer

    static constexpr int   birthFrames      = 3;    // confirmations avant naissance
    static constexpr int   pendingLifeFrames= 3;    // patience d'un candidat non confirme
    static constexpr int   deathLingerFrames= 10;   // duree de l'extinction progressive
    static constexpr float deathDecay       = 0.72f;// facteur de niveau par frame non vue

    static constexpr float mergeFreqTol = 0.03f;    // fusion post-segmentation (centroides proches)
    static constexpr float mergePanTol  = 0.15f;

    void drainFifo (ReceiverProcessor& proc)
    {
        auto& fifo = proc.getFifo();
        const auto& buf = proc.getFifoBuffer();
        int start1, size1, start2, size2;
        fifo.prepareToRead (fifo.getNumReady(), start1, size1, start2, size2);

        auto push = [this, &buf] (int start, int size)
        {
            for (int i = 0; i < size; ++i)
            {
                ringL[(size_t) ringPos] = buf[(size_t) ((start + i) * 2)];
                ringR[(size_t) ringPos] = buf[(size_t) ((start + i) * 2 + 1)];
                if (++ringPos >= fftSize) { ringPos = 0; ringFilled = true; }
            }
        };
        push (start1, size1);
        push (start2, size2);
        fifo.finishedRead (size1 + size2);
    }

    void rebuildBandMap()
    {
        const double fMin = 30.0, fMax = juce::jmin (18000.0, currentSampleRate * 0.45);
        const double binHz = currentSampleRate / (double) fftSize;
        for (int b = 0; b <= kNumBands; ++b)
        {
            const double f = fMin * std::pow (fMax / fMin, (double) b / kNumBands);
            bandEdges[(size_t) b] = juce::jlimit (1, fftSize / 2 - 1,
                                                  (int) std::round (f / binHz));
        }
    }

    void analyseSpectrum()
    {
        auto runFFT = [this] (const std::vector<float>& ring, std::vector<float>& out)
        {
            for (int i = 0; i < fftSize; ++i)
                fftData[(size_t) i] = ring[(size_t) ((ringPos + i) % fftSize)];
            std::fill (fftData.begin() + fftSize, fftData.end(), 0.0f);
            window.multiplyWithWindowingTable (fftData.data(), fftSize);
            fft.performFrequencyOnlyForwardTransform (fftData.data());
            for (int b = 0; b < kNumBands; ++b)
            {
                float m = 0.0f;
                for (int bin = bandEdges[(size_t) b]; bin <= bandEdges[(size_t) b + 1]; ++bin)
                    m = juce::jmax (m, fftData[(size_t) bin]);
                out[(size_t) b] = m;
            }
        };

        std::vector<float> magL (kNumBands), magR (kNumBands);
        runFFT (ringL, magL);
        runFFT (ringR, magR);

        constexpr float noiseFloor = 0.015f;
        std::array<float, kNumBands> rawPan {};
        for (int b = 0; b < kNumBands; ++b)
        {
            const float l = magL[(size_t) b], r = magR[(size_t) b];
            const float sum = l + r;
            rawPan[(size_t) b] = sum > noiseFloor ? (r - l) / sum : 0.0f;

            const float db   = juce::Decibels::gainToDecibels (
                                    sum * 0.5f / (float) fftSize * 4.0f, -80.0f);
            const float norm = juce::jlimit (0.0f, 1.0f, (db + 65.0f) / 65.0f);
            auto& s = bandSmooth[(size_t) b];
            s = norm > s ? s + (norm - s) * 0.55f : s + (norm - s) * 0.25f;
        }

        // Lissage leger du pan (3 bandes) : une estimation par bin isole est
        // bruitee, et le pan sert maintenant de critere de RUPTURE — un
        // bruit non lisse fragmenterait les clusters pour de mauvaises raisons.
        for (int b = 0; b < kNumBands; ++b)
        {
            const float p0 = rawPan[(size_t) juce::jmax (0, b - 1)];
            const float p1 = rawPan[(size_t) b];
            const float p2 = rawPan[(size_t) juce::jmin (kNumBands - 1, b + 1)];
            bandPan[(size_t) b] = 0.25f * p0 + 0.50f * p1 + 0.25f * p2;
        }
    }

    struct RawCluster { float pan, centroid, spread, level;
                        std::array<float, kNumBands> spec; };

    /** Segmentation frequence+pan avec hysteresis, puis fusion des morceaux
        proches (nettoie la sur-segmentation due au bruit residuel). */
    std::vector<RawCluster> segment()
    {
        const float peak = *std::max_element (bandSmooth.begin(), bandSmooth.end());
        const float onT  = juce::jmax (noiseFloorAbs, peak * onFrac);
        const float offT = juce::jmax (noiseFloorAbs * 0.6f, peak * offFrac);

        struct Cand { int lo, hi; float energy, weighted, panWeighted; };
        std::vector<Cand> raw;
        bool inside = false; int lo = -1, hi = -1, gapCount = 0, panBadCount = 0;
        float runSum = 0, runW = 0, runPanW = 0;

        auto start = [&] (int b)
        {
            inside = true; lo = hi = b; gapCount = 0; panBadCount = 0;
            runSum = bandSmooth[(size_t) b];
            runW   = runSum * (float) b / (kNumBands - 1);
            runPanW = runSum * bandPan[(size_t) b];
        };
        auto extend = [&] (int b)
        {
            hi = b;
            const float e = bandSmooth[(size_t) b];
            runSum += e; runW += e * (float) b / (kNumBands - 1); runPanW += e * bandPan[(size_t) b];
        };
        auto close = [&] () { raw.push_back ({ lo, hi, runSum, runW, runPanW }); inside = false; };

        for (int b = 0; b < kNumBands; ++b)
        {
            if (! inside) { if (bandSmooth[(size_t) b] > onT) start (b); continue; }

            const float meanPan = runSum > 1.0e-6f ? runPanW / runSum : bandPan[(size_t) b];
            const bool  eOk = bandSmooth[(size_t) b] > offT;
            const bool  pOk = std::abs (bandPan[(size_t) b] - meanPan) <= panBreakTol;

            if (eOk && pOk)          { gapCount = 0; panBadCount = 0; extend (b); continue; }
            if (! eOk && gapCount < gapTol)         { ++gapCount;    extend (b); continue; }
            if (eOk && ! pOk && panBadCount < panBridge) { ++panBadCount; extend (b); continue; }

            close();
            if (bandSmooth[(size_t) b] > onT) start (b);
        }
        if (inside) close();

        // Fusion des morceaux proches (centroide ET pan) : nettoie les
        // fractures residuelles dues au bruit plutot qu'a un vrai changement.
        for (size_t i = 0; i < raw.size(); ++i)
        {
            if (raw[i].energy <= 0.0f) continue;
            for (size_t j = i + 1; j < raw.size(); ++j)
            {
                if (raw[j].energy <= 0.0f) continue;
                const float ci = raw[i].weighted / raw[i].energy;
                const float cj = raw[j].weighted / raw[j].energy;
                const float pi = raw[i].panWeighted / raw[i].energy;
                const float pj = raw[j].panWeighted / raw[j].energy;
                if (std::abs (ci - cj) < mergeFreqTol && std::abs (pi - pj) < mergePanTol)
                {
                    raw[i].lo = juce::jmin (raw[i].lo, raw[j].lo);
                    raw[i].hi = juce::jmax (raw[i].hi, raw[j].hi);
                    raw[i].energy      += raw[j].energy;
                    raw[i].weighted    += raw[j].weighted;
                    raw[i].panWeighted += raw[j].panWeighted;
                    raw[j].energy = 0.0f;   // marque comme fusionne
                }
            }
        }

        std::vector<RawCluster> out;
        for (auto& c : raw)
        {
            if (c.energy <= 0.0f) continue;
            RawCluster r {};
            r.pan      = c.panWeighted / c.energy;
            r.centroid = c.weighted    / c.energy;

            float var = 0.0f;
            for (int k = c.lo; k <= c.hi; ++k)
            {
                const float t = (float) k / (kNumBands - 1) - r.centroid;
                var += bandSmooth[(size_t) k] * t * t;
            }
            r.spread = juce::jlimit (0.03f, 0.35f, std::sqrt (var / juce::jmax (1.0e-4f, c.energy)));
            r.level  = juce::jlimit (0.0f, 1.0f, c.energy / (float) (c.hi - c.lo + 1) * 1.4f);
            r.spec.fill (0.0f);
            for (int k = c.lo; k <= c.hi; ++k)
                r.spec[(size_t) k] = bandSmooth[(size_t) k];
            out.push_back (r);
        }

        // Garde les plus energetiques, en imposant une distance minimale
        // entre elements gardes (evite les quasi-doublons d'une meme source).
        std::sort (out.begin(), out.end(),
                  [] (auto& a, auto& b) { return a.level > b.level; });
        std::vector<RawCluster> kept;
        for (auto& c : out)
        {
            bool tooClose = false;
            for (auto& k : kept)
                if (std::abs (c.centroid - k.centroid) < mergeFreqTol * 1.5f
                    && std::abs (c.pan - k.pan) < mergePanTol * 1.5f)
                { tooClose = true; break; }
            if (! tooClose) kept.push_back (c);
            if ((int) kept.size() >= maxBlobs * 2) break;   // marge avant le tri final
        }
        return kept;
    }

    static float dist (float c1, float p1, float c2, float p2)
    {
        return std::abs (c1 - c2) + 0.30f * std::abs (p1 - p2);
    }

    void clusterAndTrack()
    {
        auto raws = segment();

        std::array<bool, maxBlobs> matched {};

        // 1) Continuite : rattacher chaque candidat au blob ACTIF le plus proche
        std::vector<int> rawToSlot (raws.size(), -1);
        for (size_t i = 0; i < raws.size(); ++i)
        {
            float best = 0.24f; int bestJ = -1;
            for (int j = 0; j < maxBlobs; ++j)
            {
                if (matched[(size_t) j] || ! blobs[(size_t) j].active) continue;
                const float d = dist (raws[i].centroid, raws[i].pan,
                                      blobs[(size_t) j].centroid, blobs[(size_t) j].pan);
                if (d < best) { best = d; bestJ = j; }
            }
            if (bestJ >= 0) { rawToSlot[i] = bestJ; matched[(size_t) bestJ] = true; }
        }

        // 2) Mise a jour des blobs continues, extinction progressive des autres
        for (int j = 0; j < maxBlobs; ++j)
        {
            if (matched[(size_t) j]) { framesSinceSeen[(size_t) j] = 0; continue; }
            if (! blobs[(size_t) j].active) continue;

            ++framesSinceSeen[(size_t) j];
            blobs[(size_t) j].level *= deathDecay;
            if (framesSinceSeen[(size_t) j] > deathLingerFrames || blobs[(size_t) j].level < 0.015f)
                blobs[(size_t) j] = {};   // extinction complete, slot libere
        }

        auto glide = [] (float cur, float target, float a) { return cur + (target - cur) * a; };
        for (size_t i = 0; i < raws.size(); ++i)
        {
            if (rawToSlot[i] < 0) continue;
            auto& d = blobs[(size_t) rawToSlot[i]];
            d.active   = true;
            d.pan      = glide (d.pan,      raws[i].pan,      0.28f);
            d.centroid = glide (d.centroid, raws[i].centroid, 0.22f);
            d.spread   = glide (d.spread,   raws[i].spread,   0.22f);
            d.level    = glide (d.level,    raws[i].level,    0.35f);
            d.width    = juce::jlimit (0.75f, 1.35f, 1.0f + raws[i].spread * 0.6f);
            d.spectrum = raws[i].spec;
        }

        // 3) Candidats non rattaches -> file d'attente de naissance
        for (size_t i = 0; i < raws.size(); ++i)
        {
            if (rawToSlot[i] >= 0) continue;

            int bestP = -1; float best = 0.22f;
            for (size_t p = 0; p < pending.size(); ++p)
            {
                const float dd = dist (raws[i].centroid, raws[i].pan,
                                       pending[p].centroid, pending[p].pan);
                if (dd < best) { best = dd; bestP = (int) p; }
            }

            if (bestP >= 0)
            {
                auto& pd = pending[(size_t) bestP];
                pd.centroid = raws[i].centroid; pd.pan = raws[i].pan;
                pd.raw = raws[i]; pd.hitCount++; pd.life = pendingLifeFrames;
            }
            else
            {
                Pending pd; pd.centroid = raws[i].centroid; pd.pan = raws[i].pan;
                pd.raw = raws[i]; pd.hitCount = 1; pd.life = pendingLifeFrames;
                pending.push_back (pd);
            }
        }

        // 4) Naissance : promouvoir les candidats assez confirmes
        for (auto it = pending.begin(); it != pending.end(); )
        {
            if (it->hitCount >= birthFrames)
            {
                int freeSlot = -1;
                for (int j = 0; j < maxBlobs; ++j)
                    if (! blobs[(size_t) j].active) { freeSlot = j; break; }

                if (freeSlot < 0)
                {
                    // Aucun slot libre : n'evince un blob mourant que si le
                    // nouveau son est nettement plus fort — jamais un blob
                    // stable et toujours present.
                    int worst = -1; float worstLevel = 1.0e9f;
                    for (int j = 0; j < maxBlobs; ++j)
                        if (blobs[(size_t) j].active && framesSinceSeen[(size_t) j] > 0
                            && blobs[(size_t) j].level < worstLevel)
                        { worstLevel = blobs[(size_t) j].level; worst = j; }
                    if (worst >= 0 && it->raw.level > worstLevel * 1.3f)
                        freeSlot = worst;
                }

                if (freeSlot >= 0)
                {
                    auto& d = blobs[(size_t) freeSlot];
                    d.active = true; d.id = nextId++;
                    d.pan = it->raw.pan; d.centroid = it->raw.centroid;
                    d.spread = it->raw.spread; d.level = it->raw.level * 0.4f; // fondu d'entree
                    d.width = juce::jlimit (0.75f, 1.35f, 1.0f + it->raw.spread * 0.6f);
                    d.colour = juce::Colour::fromHSV (
                                  std::fmod ((float) d.id * 0.61803398875f, 1.0f), 0.62f, 0.92f, 1.0f);
                    d.spectrum = it->raw.spec;
                    framesSinceSeen[(size_t) freeSlot] = 0;
                    it = pending.erase (it);
                    continue;
                }
            }
            if (--it->life <= 0) it = pending.erase (it);
            else ++it;
        }
    }

    struct Pending { float centroid, pan; int hitCount, life; RawCluster raw; };
    std::vector<Pending> pending;

    double currentSampleRate = 44100.0;
    std::vector<float> ringL, ringR;
    int  ringPos = 0;
    bool ringFilled = false;

    juce::dsp::FFT fft { fftOrder };
    juce::dsp::WindowingFunction<float> window { fftSize,
        juce::dsp::WindowingFunction<float>::hann };
    std::vector<float> fftData = std::vector<float> ((size_t) fftSize * 2, 0.0f);

    std::array<int, kNumBands + 1>   bandEdges {};
    std::array<float, kNumBands>     bandSmooth {};
    std::array<float, kNumBands>     bandPan {};

    std::array<MasterBlob, maxBlobs> blobs {};
    std::array<int, maxBlobs>        framesSinceSeen {};
    int nextId = 0;
};

} // namespace gibson
