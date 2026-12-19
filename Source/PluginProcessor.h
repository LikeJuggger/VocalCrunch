#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include "Engine.h"

class VocalCrunchProcessor : public juce::AudioProcessor
{
public:
    VocalCrunchProcessor();
    ~VocalCrunchProcessor() override = default;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "VocalCrunch"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.3; }
    juce::AudioProcessorParameter* getBypassParameter() const override { return apvts.getParameter ("bypass"); }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;

    juce::AudioProcessorValueTreeState apvts;

    // ---- built-in test player (used in Standalone) ----
    bool loadFile (const juce::File& f);
    void setPlaying (bool p) { playing.store (p); }
    bool isPlaying() const { return playing.load(); }
    bool hasFile() const { return fileLoaded.load(); }
    juce::String loadedName;

    std::atomic<float> mIn { 0 }, mOut { 0 }, mStab { 0 }, mRider { 0 }, mComp { 0 };

private:
    VocalCrunchEngine dsp;
    std::atomic<float>* amountParam = nullptr;
    std::atomic<float>* bypassParam = nullptr;
    std::atomic<float>* iphoneParam = nullptr;

    juce::AudioFormatManager formats;
    juce::SpinLock playerLock;
    juce::AudioBuffer<float> fileBuf;
    double fileRate = 44100, deviceRate = 44100, playPos = 0;
    std::atomic<bool> playing { false }, fileLoaded { false };

    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (VocalCrunchProcessor)
};
