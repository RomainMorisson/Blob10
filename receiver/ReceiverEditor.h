/*
  ReceiverEditor.h  (v3) — Visualiseur 3D "The Art of Mixing".

  Mapping (David Gibson) :
    X = panoramique, Y = fréquence (log, graves en bas), Z = amplitude
    (fort = proche). Un blob par piste, reconstruit à 60 fps.

  v3 :
   - contexte OpenGL 3.2 core + VAO (obligatoire sur macOS moderne pour que
     glVertexAttribPointer fonctionne — sinon écran noir silencieux)
   - statut du shader/GL exposé à la GUI (erreur de link visible)
   - bouton "piste TEST" : injecte une piste synthétique directement dans la
     mémoire partagée -> teste TOUT le pipeline Receiver sans aucun Sender
   - bandeau de diagnostic dans une bande réservée (jamais recouvert par le GL)
   - reconnexion IPC automatique
*/
#pragma once
#include <juce_opengl/juce_opengl.h>
#include "ReceiverProcessor.h"
#include "MasterAnalyzer.h"

//==============================================================================
class Visualizer3D : public juce::Component,
                     private juce::OpenGLRenderer
{
public:
    explicit Visualizer3D (ReceiverProcessor&);
    ~Visualizer3D() override;

    //-- OpenGLRenderer
    void newOpenGLContextCreated() override;
    void renderOpenGL() override;
    void openGLContextClosing() override;

    //-- Caméra orbitale + saisie des blobs
    void mouseDown  (const juce::MouseEvent&) override;
    void mouseDrag  (const juce::MouseEvent&) override;
    void mouseUp    (const juce::MouseEvent&) override;
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails&) override;

    int getSelectedSlot() const noexcept { return selectedSlot; }

    /** "OK" si le pipeline GL est opérationnel, sinon l'erreur de compilation/link. */
    juce::String getGLStatus() const;

    /** Lecture IPC (attach/retry sur le thread message, readAll multi-thread). */
    gibson::MixReader reader;

    //== Mode Master : lit le bus directement, sans aucun Sender ===============
    bool masterMode = false;
    void setMasterMode (bool on) { masterMode = on; }
    bool isMasterMode() const noexcept { return masterMode; }
    gibson::MasterAnalyzer masterAnalyzer;

private:
    struct BlobGpu               // ressources GPU par slot
    {
        unsigned int vbo = 0, ibo = 0;   // GLuint
        int indexCount = 0;
    };

    /** État lissé dans le temps, un par piste.

        Le Sender publie des valeurs instantanées qui sautent à 30 Hz. On ne
        les dessine jamais telles quelles : on les intègre ici avec des
        constantes de temps lentes (~0.2 s en montée, ~0.8 s en descente),
        ce qui donne une forme qui respire au lieu de vibrer.
    */
    struct BlobState
    {
        bool  init = false;
        float rms = 0.0f, pan = 0.0f;
        float centroid = 0.5f;      // centre de gravité spectral, 0..1
        float spread   = 0.3f;      // étalement spectral, 0..1

        // --- Perception ------------------------------------------------------
        float energy  = 0.0f;       // moyenne longue de rms^2 (domaine energie)
        float pkTrack = 0.0f;       // suiveur de crete (pour le facteur de crete)
        float loudDb  = -60.0f;     // niveau PERCU en dB, apres penalite de dynamique
        float width   = 1.0f;       // largeur stereo percue (0.6 mono .. 1.55 tres large)
        float tiltCtrl = 0.0f;      // tilt applique (deplace le blob DIRECTEMENT)

        std::array<float, gibson::kNumBands> spec {};
    };

    void updateBlobState (const gibson::TrackData&, int slot, float dt, bool fast);
    static gibson::TrackData masterBlobToTrackData (const gibson::MasterBlob&);
    void uploadBlobMesh (int slot);   // construit + envoie la geometrie au GPU
    void drawBlobMesh   (int slot);   // la dessine (appelable plusieurs fois :
                                      // reflet, halo, corps)

    ReceiverProcessor& proc;
    juce::OpenGLContext context;

    std::unique_ptr<juce::OpenGLShaderProgram> shader;
    unsigned int vao = 0;                // GLuint
    std::array<BlobGpu, gibson::kMaxTracks>   blobs;
    std::array<BlobState, gibson::kMaxTracks> states;
    juce::int64 lastFrameMs = 0;
    float animTime = 0.0f;                       // horloge d'animation

    //-- Decor de scene (construit une fois)
    std::unique_ptr<juce::OpenGLShaderProgram> bgShader;   // degrade de fond
    unsigned int bgVbo = 0;
    unsigned int gridVbo = 0;            // GLuint
    int    gridVerts = 0;

    std::array<gibson::MixReader::Snapshot, gibson::kMaxTracks> snaps;

    // Caméra
    float camYaw = 0.35f, camPitch = 0.25f, camDist = 16.0f;
    juce::Point<float> lastMouse;

    // Saisie / edition d'un blob
    enum class Drag { none, orbit, moveBlob, volumeBlob };
    Drag  dragMode = Drag::none;
    int   selectedSlot = -1;
    juce::Point<float> dragOrigin;
    float startPan = 0, startTilt = 0, startGainDb = 0;   // valeurs au mouseDown
    float grabViewW = 10.0f;                              // profondeur du blob saisi

    int  pickBlobAt (juce::Point<float> p, float* outViewW);
    void computeCamera (std::array<float,16>& proj, std::array<float,16>& view) const;

    // Buffers CPU réutilisés (zéro alloc par frame)
    std::vector<float>    vertexScratch;
    std::vector<uint32_t> indexScratch;

    // Statut GL partagé thread GL -> thread message
    mutable juce::CriticalSection statusLock;
    juce::String glStatus { "initialisation..." };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (Visualizer3D)
};

//==============================================================================
/** Éditeur principal : zone 3D + panneau latéral + bandeau diag + piste TEST. */
class ReceiverEditor : public juce::AudioProcessorEditor,
                       private juce::Timer
{
public:
    explicit ReceiverEditor (ReceiverProcessor&);
    ~ReceiverEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;   // panneau + retry IPC + piste TEST (15 Hz)
    void publishTestTrack();

    ReceiverProcessor& proc;
    Visualizer3D visualizer;

    struct TrackRow
    {
        int slot = -1;
        std::unique_ptr<juce::ToggleButton> toggle;
        juce::Colour colour;
    };
    std::vector<TrackRow> rows;
    juce::Component trackPanel;

    //-- Bandeau de reglage du blob selectionne (Gain / Pan / Tilt / Width)
    juce::Slider sGain, sPan, sTilt, sWidth;
    juce::Label  lGain, lPan, lTilt, lWidth;
    juce::Rectangle<int> controlBounds;
    juce::String selName;
    juce::Colour selColour;

    // Piste de test synthétique (valide le pipeline sans aucun Sender)
    juce::TextButton testButton  { "Injecter une piste TEST" };
    juce::TextButton modeButton  { "Mode : Pistes (Senders)" };
    gibson::TrackWriter testWriter;
    bool   testActive = false;
    double testPhase  = 0.0;

    juce::Rectangle<int> footerBounds;   // bande réservée au diagnostic
    juce::String cachedPath;
    int ipcRetryCountdown = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ReceiverEditor)
};
