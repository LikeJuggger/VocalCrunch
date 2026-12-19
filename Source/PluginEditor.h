#pragma once
#include <juce_audio_utils/juce_audio_utils.h>
#include "PluginProcessor.h"

class VocalCrunchEditor : public juce::AudioProcessorEditor,
                          public juce::FileDragAndDropTarget,
                          private juce::Timer
{
public:
    explicit VocalCrunchEditor (VocalCrunchProcessor&);
    ~VocalCrunchEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;
    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void filesDropped (const juce::StringArray& files, int, int) override;
private:
    void timerCallback() override;
    void openFile (const juce::File&);
    VocalCrunchProcessor& proc;
    bool standalone = false;

    juce::Slider knob, iphKnob;
    juce::TextButton abButton { "A/B  (dry)" }, loadButton { "Load WAV" }, playButton { "Play" };
    juce::Label fileLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> knobAtt, iphAtt;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> abAtt;
    std::unique_ptr<juce::FileChooser> chooser;
    float vIn = 0, vOut = 0, vStab = 0, vRider = 0, vComp = 0;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (VocalCrunchEditor)
};
