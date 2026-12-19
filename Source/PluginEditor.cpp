#include "PluginEditor.h"

namespace { const juce::Colour bg (0xff16171a), panel (0xff222428), accent (0xffe8a33d), txt (0xffd8d8d8); }

VocalCrunchEditor::VocalCrunchEditor (VocalCrunchProcessor& p) : AudioProcessorEditor (&p), proc (p)
{
    standalone = (p.wrapperType == juce::AudioProcessor::wrapperType_Standalone);

    auto styleKnob = [this] (juce::Slider& k, juce::Colour c, double def)
    {
        k.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        k.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 80, 22);
        k.setColour (juce::Slider::rotarySliderFillColourId, c);
        k.setColour (juce::Slider::rotarySliderOutlineColourId, panel.brighter (0.15f));
        k.setColour (juce::Slider::thumbColourId, c);
        k.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        k.setTextValueSuffix (" %");
        k.setDoubleClickReturnValue (true, def);
        addAndMakeVisible (k);
    };
    styleKnob (knob, accent, 50.0);
    styleKnob (iphKnob, juce::Colour (0xff5ab4e6), 0.0);
    knobAtt = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.apvts, "amount", knob);
    iphAtt  = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.apvts, "iphone", iphKnob);

    abButton.setClickingTogglesState (true);
    abButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xffc0392b));
    addAndMakeVisible (abButton);
    abAtt = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment> (p.apvts, "bypass", abButton);

    if (standalone)
    {
        addAndMakeVisible (loadButton);
        addAndMakeVisible (playButton);
        addAndMakeVisible (fileLabel);
        fileLabel.setColour (juce::Label::textColourId, txt.withAlpha (0.7f));
        fileLabel.setText (juce::String::fromUTF8 (u8"Перетягни сюди WAV або натисни Load WAV"), juce::dontSendNotification);
        fileLabel.setJustificationType (juce::Justification::centred);
        loadButton.onClick = [this]
        {
            chooser = std::make_unique<juce::FileChooser> (juce::String::fromUTF8 (u8"Вибери вокал"), juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.mp3");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                  [this] (const juce::FileChooser& fc) { if (fc.getResult().existsAsFile()) openFile (fc.getResult()); });
        };
        playButton.setClickingTogglesState (true);
        playButton.setColour (juce::TextButton::buttonOnColourId, accent.darker (0.3f));
        playButton.onClick = [this]
        {
            proc.setPlaying (playButton.getToggleState());
            playButton.setButtonText (playButton.getToggleState() ? "Stop" : "Play");
        };
    }
    setSize (560, standalone ? 470 : 400);
    startTimerHz (30);
}

VocalCrunchEditor::~VocalCrunchEditor() { stopTimer(); }

void VocalCrunchEditor::openFile (const juce::File& f)
{
    if (proc.loadFile (f))
    {
        fileLabel.setText (proc.loadedName, juce::dontSendNotification);
        playButton.setToggleState (true, juce::sendNotification);
    }
    else fileLabel.setText (juce::String::fromUTF8 (u8"Не вдалось відкрити файл"), juce::dontSendNotification);
}

void VocalCrunchEditor::filesDropped (const juce::StringArray& files, int, int)
{
    if (standalone && files.size() > 0) openFile (juce::File (files[0]));
}

void VocalCrunchEditor::timerCallback()
{
    auto toNorm = [] (float lin) { return juce::jlimit (0.0f, 1.0f, (juce::Decibels::gainToDecibels (lin, -60.0f) + 60.0f) / 60.0f); };
    vIn = toNorm (proc.mIn.load());  vOut = toNorm (proc.mOut.load());
    vStab = proc.mStab.load(); vRider = proc.mRider.load(); vComp = proc.mComp.load();
    repaint (0, 60, 40, 240); repaint (getWidth() - 45, 60, 45, 240);
    repaint (0, 355, getWidth(), 28);
}

void VocalCrunchEditor::paint (juce::Graphics& g)
{
    g.fillAll (bg);
    g.setColour (txt);
    g.setFont (juce::Font (22.0f, juce::Font::bold));
    g.drawText ("VOCALCRUNCH", 20, 14, 260, 30, juce::Justification::left);
    g.setFont (juce::Font (12.0f));
    g.setColour (txt.withAlpha (0.5f));
    g.drawText ("v0.2 test", getWidth() - 100, 18, 80, 24, juce::Justification::right);

    // meters
    auto meter = [&] (int x, const char* name, float v)
    {
        juce::Rectangle<float> r ((float) x, 70.0f, 14.0f, 200.0f);
        g.setColour (panel); g.fillRoundedRectangle (r, 3.0f);
        auto fill = r.withTrimmedTop (r.getHeight() * (1.0f - v));
        g.setColour (v > 0.97f ? juce::Colours::red : accent.withAlpha (0.85f)); g.fillRoundedRectangle (fill, 3.0f);
        g.setColour (txt.withAlpha (0.6f)); g.setFont (juce::Font (11.0f));
        g.drawText (name, x - 10, 274, 34, 14, juce::Justification::centred);
    };
    meter (24, "IN", vIn);
    g.setColour (txt.withAlpha (0.8f)); g.setFont (juce::Font (13.0f, juce::Font::bold));
    g.drawText ("VOCAL", 60, 52, 220, 18, juce::Justification::centred);
    g.drawText ("iPHONE", getWidth() - 280, 52, 220, 18, juce::Justification::centred);
    meter (getWidth() - 38, "OUT", vOut);

    // activity readout
    const int y = 360;
    g.setColour (txt.withAlpha (0.75f)); g.setFont (juce::Font (12.0f));
    juce::String s;
    s << "Rider " << juce::String (vRider, 1) << " dB    Stabilizer -" << juce::String (vStab, 1)
      << " dB    Comp " << juce::String (vComp, 1) << " dB";
    g.drawText (s, 0, y, getWidth(), 18, juce::Justification::centred);
}

void VocalCrunchEditor::resized()
{
    knob.setBounds (60, 70, 220, 230);
    iphKnob.setBounds (getWidth() - 280, 70, 220, 230);
    abButton.setBounds (getWidth() / 2 - 70, 315, 140, 34);
    if (standalone)
    {
        loadButton.setBounds (40, 395, 160, 32);
        playButton.setBounds (getWidth() - 200, 395, 160, 32);
        fileLabel.setBounds (20, 435, getWidth() - 40, 24);
    }
}
