/*
  ReceiverProcessor.h — Plugin RECEIVER.
  Aucun traitement audio : pass-through absolu. Le seul travail fait ici est
  de pousser l'audio entrant dans un FIFO lock-free, pour que l'editeur
  (thread message) puisse l'analyser en "mode Master" -> lire n'importe quel
  bus (le master, un groupe...) SANS le moindre Sender pose dessus.
*/
#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include "../common/GibsonShared.h"

class ReceiverProcessor : public juce::AudioProcessor
{
public:
    ReceiverProcessor()
        : AudioProcessor (BusesProperties()
              .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true))
    {
        fifoBuffer.resize ((size_t) fifo.getTotalSize(), 0.0f);   // stereo entrelace
    }

    void prepareToPlay (double sampleRate, int) override
    {
        currentSampleRate = sampleRate;
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainInputChannelSet() == l.getMainOutputChannelSet();
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        // >>> PASS-THROUGH TOTAL : le buffer n'est jamais modifie. <<<
        const int numCh = buffer.getNumChannels();
        const int n     = buffer.getNumSamples();
        if (n == 0) return;

        const float* L = buffer.getReadPointer (0);
        const float* R = numCh > 1 ? buffer.getReadPointer (1) : L;

        int start1, size1, start2, size2;
        fifo.prepareToWrite (n, start1, size1, start2, size2);
        auto push = [&] (int start, int size, int offset)
        {
            for (int i = 0; i < size; ++i)
            {
                fifoBuffer[(size_t) (start * 2)]     = L[offset + i];
                fifoBuffer[(size_t) (start * 2 + 1)] = R[offset + i];
                ++start;
            }
        };
        push (start1, size1, 0);
        push (start2, size2, size1);
        fifo.finishedWrite (size1 + size2);
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override                  { return true; }

    const juce::String getName() const override      { return "Gibson Receiver"; }
    bool acceptsMidi() const override                { return false; }
    bool producesMidi() const override               { return false; }
    double getTailLengthSeconds() const override      { return 0.0; }

    int getNumPrograms() override                    { return 1; }
    int getCurrentProgram() override                 { return 0; }
    void setCurrentProgram (int) override            {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}

    /** Pistes masquees par l'utilisateur (index de slot), partage avec la GUI. */
    std::array<std::atomic<bool>, gibson::kMaxTracks> hidden {};

    //== Acces pour l'analyseur "Mode Master" (thread message) =================
    juce::AbstractFifo& getFifo() noexcept          { return fifo; }
    const std::vector<float>& getFifoBuffer() const { return fifoBuffer; }
    double getSampleRate() const noexcept           { return currentSampleRate; }

private:
    static constexpr int fftSize = 2048;
    juce::AbstractFifo fifo { fftSize * 4 };
    std::vector<float> fifoBuffer;              // entrelace L,R,L,R...
    double currentSampleRate = 44100.0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ReceiverProcessor)
};
