#include "ReceiverEditor.h"
#include <cmath>
#include <algorithm>

using namespace juce::gl;

//==============================================================================
// Petites maths mat4 (column-major, sans ambiguïté d'ordre de multiplication)
//==============================================================================
namespace m4
{
    using Mat = std::array<float, 16>;

    inline Mat identity()
    {
        return { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
    }

    inline Mat mul (const Mat& a, const Mat& b)   // résultat = a * b (b appliquée d'abord)
    {
        Mat r {};
        for (int c = 0; c < 4; ++c)
            for (int l = 0; l < 4; ++l)
                for (int k = 0; k < 4; ++k)
                    r[c*4 + l] += a[k*4 + l] * b[c*4 + k];
        return r;
    }

    inline Mat translate (float x, float y, float z)
    {
        auto r = identity();
        r[12] = x; r[13] = y; r[14] = z;
        return r;
    }

    inline Mat rotX (float a)
    {
        auto r = identity();
        r[5] = std::cos (a);  r[6]  = std::sin (a);
        r[9] = -std::sin (a); r[10] = std::cos (a);
        return r;
    }

    inline Mat scale (float x, float y, float z)
    {
        auto r = identity();
        r[0] = x; r[5] = y; r[10] = z;
        return r;
    }

    inline Mat rotY (float a)
    {
        auto r = identity();
        r[0] = std::cos (a);  r[2]  = -std::sin (a);
        r[8] = std::sin (a);  r[10] = std::cos (a);
        return r;
    }

    inline Mat perspective (float fovDeg, float aspect, float zNear, float zFar)
    {
        const float f = 1.0f / std::tan (juce::degreesToRadians (fovDeg) * 0.5f);
        Mat r {};
        r[0]  = f / aspect;
        r[5]  = f;
        r[10] = (zFar + zNear) / (zNear - zFar);
        r[11] = -1.0f;
        r[14] = (2.0f * zFar * zNear) / (zNear - zFar);
        return r;
    }
}

//==============================================================================
// Shaders GLSL 1.x — traduits vers GLSL 1.5 par JUCE (contexte 3.2 core)
//==============================================================================
static const char* kVertexShader = R"(
    attribute vec3 position;
    attribute vec3 normal;
    uniform   mat4 projectionMatrix;
    uniform   mat4 viewModelMatrix;
    varying   vec3 vNormal;
    void main()
    {
        vNormal     = (viewModelMatrix * vec4 (normal, 0.0)).xyz;
        gl_Position = projectionMatrix * (viewModelMatrix * vec4 (position, 1.0));
    }
)";

static const char* kFragmentShader = R"(
    uniform vec4  colour;
    uniform float glow;     // 0 = objet mat, >0 = orbe lumineux (suit le volume)
    uniform float selected; // 1 = blob saisi : lisere blanc
    varying vec3  vNormal;
    void main()
    {
        vec3  n    = normalize (vNormal);

        // Deux sources : une cle chaude en haut-droite, un fill froid a gauche
        float key  = max (dot (n, normalize (vec3 ( 0.40, 0.65, 0.60))), 0.0);
        float fill = max (dot (n, normalize (vec3 (-0.55, 0.15, 0.45))), 0.0);
        float lit  = 0.20 + 0.62 * key + 0.24 * fill;

        // Fresnel : les bords rasants s'illuminent -> effet bulle de verre.
        // En espace vue, la camera regarde selon Z : rim = 1 - |n.z|
        float rim  = pow (1.0 - abs (n.z), 2.6);

        vec3 c = colour.rgb * lit
               + colour.rgb * rim * (0.22 + 0.45 * glow)  // lisere discret
               + colour.rgb * glow * 0.28                 // legere incandescence
               + vec3 (rim) * 0.55 * selected;            // halo blanc = saisi
        gl_FragColor = vec4 (c, colour.a);
    }
)";

// Fond : simple degrade vertical plein ecran, dessine avant tout le reste
static const char* kBgVertexShader = R"(
    attribute vec2 position;
    varying float vY;
    void main()
    {
        vY = position.y * 0.5 + 0.5;
        gl_Position = vec4 (position, 0.9995, 1.0);
    }
)";
static const char* kBgFragmentShader = R"(
    uniform vec4 topColour;
    uniform vec4 bottomColour;
    varying float vY;
    void main() { gl_FragColor = mix (bottomColour, topColour, vY); }
)";

//==============================================================================
// Constantes de mise en scène (mapping Gibson)
//==============================================================================
namespace stage
{
    constexpr float panWidth   = 6.0f;   // X : -6 .. +6
    constexpr float freqHeight = 8.0f;   // Y : 0 (graves) .. 8 (aigus)
    constexpr float zQuiet     = -9.0f;  // Z : silence = loin
    constexpr float zLoud      = 3.5f;   //     0 dBFS  = proche

    constexpr int   radialSegs = 28;     // segments autour de l'axe Y (rondeur)
    constexpr int   profileRows = 40;    // sections horizontales du blob

    // --- Forme -------------------------------------------------------------
    constexpr float sizeMin    = 0.25f;  // rayon a -60 dB
    constexpr float sizeMax    = 1.70f;  // rayon a   0 dB
    constexpr float heightMin  = 0.95f;  // demi-hauteur d'un son tres pur
    constexpr float heightMax  = 3.20f;  // demi-hauteur d'un son tres large
    constexpr float detail     = 0.28f;  // 0 = ovale parfait, 1 = tres decoupe

    // --- Bande utile ------------------------------------------------------
    // La coupure basse est MINIMALE : un kick vit a 50-80 Hz, soit tout en
    // bas de nos bandes log — le fenetrer le ferait flotter a mi-hauteur.
    constexpr float bandLo     = 0.02f;  // ~32 Hz : on ne coupe que l'infra
    constexpr float bandHi     = 0.90f;  // souffle d'extreme-aigu
    constexpr float fadeLoFrac = 0.04f;  // fondu bas tres court
    constexpr float fadeHiFrac = 0.12f;  // fondu haut plus doux
    constexpr float noiseFloor = 0.10f;  // en dessous : considere comme nul

    // --- Temps (secondes) --------------------------------------------------
    constexpr float attack     = 0.15f;  // montee
    constexpr float release    = 0.50f;  // descente
    constexpr float blurBands  = 7.0f;   // lissage frequentiel (rondeur)

    // --- Plage de niveau affichee : -48..0 dB (au lieu de -60) -------------
    // Resserre la dynamique visuelle : -6 dB au fader se VOIT.
    constexpr float dbFloor    = -48.0f;
}

//==============================================================================
// Visualizer3D
//==============================================================================
Visualizer3D::Visualizer3D (ReceiverProcessor& p) : proc (p)
{
    reader.attach();   // en cas d'échec, l'éditeur retentera périodiquement

    // 3.2 core : indispensable sur macOS moderne. Sans VAO associé, tous les
    // appels glVertexAttribPointer échouent silencieusement -> écran noir.
    context.setOpenGLVersionRequired (juce::OpenGLContext::openGL3_2);
    context.setRenderer (this);
    context.setContinuousRepainting (true);   // ~60 fps, cadencé par le GPU
    context.setComponentPaintingEnabled (false);
    context.attachTo (*this);
}

Visualizer3D::~Visualizer3D()
{
    context.detach();
}

juce::String Visualizer3D::getGLStatus() const
{
    const juce::ScopedLock l (statusLock);
    return glStatus;
}

//------------------------------------------------------------------------------
void Visualizer3D::newOpenGLContextCreated()
{
    glGenVertexArrays (1, &vao);
    glBindVertexArray (vao);

    // --- Shader principal ----------------------------------------------------
    shader = std::make_unique<juce::OpenGLShaderProgram> (context);
    const bool ok =
        shader->addVertexShader   (juce::OpenGLHelpers::translateVertexShaderToV3   (kVertexShader))
     && shader->addFragmentShader (juce::OpenGLHelpers::translateFragmentShaderToV3 (kFragmentShader))
     && shader->link();

    {
        const juce::ScopedLock l (statusLock);
        glStatus = ok ? "OK" : "shader: " + shader->getLastError();
    }
    if (! ok) { shader.reset(); return; }

    // --- Shader de fond ------------------------------------------------------
    bgShader = std::make_unique<juce::OpenGLShaderProgram> (context);
    if (! (bgShader->addVertexShader   (juce::OpenGLHelpers::translateVertexShaderToV3   (kBgVertexShader))
        && bgShader->addFragmentShader (juce::OpenGLHelpers::translateFragmentShaderToV3 (kBgFragmentShader))
        && bgShader->link()))
        bgShader.reset();   // pas bloquant : on retombe sur un fond uni

    const float quad[] = { -1,-1,  1,-1,  -1,1,  1,1 };
    glGenBuffers (1, &bgVbo);
    glBindBuffer (GL_ARRAY_BUFFER, bgVbo);
    glBufferData (GL_ARRAY_BUFFER, sizeof (quad), quad, GL_STATIC_DRAW);

    // --- Grille de sol -------------------------------------------------------
    std::vector<float> g;
    auto pushLine = [&g] (float x1, float z1, float x2, float z2)
    {
        g.insert (g.end(), { x1, 0, z1,  0, 1, 0,
                             x2, 0, z2,  0, 1, 0 });
    };
    for (int i = -4; i <= 4; ++i)
    {
        pushLine (i * 2.0f, stage::zQuiet, i * 2.0f, stage::zLoud + 1.0f);
        pushLine (-stage::panWidth - 2.0f, i * 1.5f - 3.0f,
                   stage::panWidth + 2.0f, i * 1.5f - 3.0f);
    }
    gridVerts = (int) g.size() / 6;
    glGenBuffers (1, &gridVbo);
    glBindBuffer (GL_ARRAY_BUFFER, gridVbo);
    glBufferData (GL_ARRAY_BUFFER, (GLsizeiptr) (g.size() * sizeof (float)),
                  g.data(), GL_STATIC_DRAW);

}

void Visualizer3D::openGLContextClosing()
{
    for (auto& b : blobs)
    {
        if (b.vbo) glDeleteBuffers (1, &b.vbo);
        if (b.ibo) glDeleteBuffers (1, &b.ibo);
        b = {};
    }
    if (gridVbo)    { glDeleteBuffers (1, &gridVbo); gridVbo = 0; }
    if (bgVbo)      { glDeleteBuffers (1, &bgVbo); bgVbo = 0; }
    if (vao)        { glDeleteVertexArrays (1, &vao); vao = 0; }
    shader.reset();
    bgShader.reset();
}

//------------------------------------------------------------------------------
void Visualizer3D::renderOpenGL()
{
    jassert (juce::OpenGLHelpers::isContextActive());

    const float scale = (float) context.getRenderingScale();
    glViewport (0, 0, juce::roundToInt (scale * (float) getWidth()),
                      juce::roundToInt (scale * (float) getHeight()));

    juce::OpenGLHelpers::clear (juce::Colour (0xff05070c));

    if (shader == nullptr)
        return;

    glBindVertexArray (vao);

    // ========== 1. Fond : degrade de nuit ====================================
    if (bgShader != nullptr)
    {
        glDisable (GL_DEPTH_TEST);
        glDisable (GL_BLEND);
        bgShader->use();
        juce::OpenGLShaderProgram::Uniform (*bgShader, "topColour")
            .set (0.020f, 0.028f, 0.055f, 1.0f);      // zenith : bleu nuit profond
        juce::OpenGLShaderProgram::Uniform (*bgShader, "bottomColour")
            .set (0.075f, 0.095f, 0.150f, 1.0f);      // horizon : leger halo

        glBindBuffer (GL_ARRAY_BUFFER, bgVbo);
        const GLint bgPos = glGetAttribLocation (bgShader->getProgramID(), "position");
        glEnableVertexAttribArray ((GLuint) bgPos);
        glVertexAttribPointer ((GLuint) bgPos, 2, GL_FLOAT, GL_FALSE, 0, (void*) 0);
        glDrawArrays (GL_TRIANGLE_STRIP, 0, 4);
        glDisableVertexAttribArray ((GLuint) bgPos);
    }

    glEnable (GL_DEPTH_TEST);
    glEnable (GL_BLEND);
    glBlendFunc (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    shader->use();

    // ========== 2. Camera ====================================================
    const float aspect = (float) getWidth() / juce::jmax (1.0f, (float) getHeight());
    const auto proj    = m4::perspective (50.0f, aspect, 1.0f, 120.0f);
    const auto view    = m4::mul (m4::translate (0.0f, -3.5f, -camDist),
                          m4::mul (m4::rotX (camPitch), m4::rotY (camYaw)));

    juce::OpenGLShaderProgram::Uniform uProj (*shader, "projectionMatrix");
    juce::OpenGLShaderProgram::Uniform uView (*shader, "viewModelMatrix");
    juce::OpenGLShaderProgram::Uniform uCol  (*shader, "colour");
    juce::OpenGLShaderProgram::Uniform uGlow (*shader, "glow");
    juce::OpenGLShaderProgram::Uniform uSel  (*shader, "selected");

    uProj.setMatrix4 (proj.data(), 1, false);
    uGlow.set (0.0f);
    uSel.set (0.0f);

    const GLint posLoc  = glGetAttribLocation (shader->getProgramID(), "position");
    const GLint normLoc = glGetAttribLocation (shader->getProgramID(), "normal");
    if (posLoc < 0 || normLoc < 0)
        return;
    glEnableVertexAttribArray ((GLuint) posLoc);
    glEnableVertexAttribArray ((GLuint) normLoc);

    auto bindGeom = [posLoc, normLoc] ()
    {
        glVertexAttribPointer ((GLuint) posLoc,  3, GL_FLOAT, GL_FALSE,
                               6 * sizeof (float), (void*) 0);
        glVertexAttribPointer ((GLuint) normLoc, 3, GL_FLOAT, GL_FALSE,
                               6 * sizeof (float), (void*) (3 * sizeof (float)));
    };

    // ========== 3. Grille de sol =============================================
    uView.setMatrix4 (view.data(), 1, false);
    uCol.set (0.26f, 0.32f, 0.46f, 0.28f);
    glBindBuffer (GL_ARRAY_BUFFER, gridVbo);
    bindGeom();
    glDrawArrays (GL_LINES, 0, gridVerts);

    // ========== 5. Pistes : Senders, OU bus Master direct ====================
    const auto nowMs = juce::Time::currentTimeMillis();
    float dt = lastFrameMs > 0 ? (float) (nowMs - lastFrameMs) * 0.001f : 0.016f;
    dt = juce::jlimit (0.001f, 0.100f, dt);
    lastFrameMs = nowMs;
    animTime += dt;

    // Buffer stable pour les TrackData synthetiques du mode Master (evite
    // de reconstruire un tableau a chaque frame -> zero allocation)
    static std::array<gibson::TrackData, gibson::MasterAnalyzer::maxBlobs> masterData;

    struct Visible { int slot; float x, z, viewZ, glow;
                     const gibson::TrackData* d; };
    std::array<Visible, gibson::kMaxTracks> vis;
    int nVis = 0;

    if (masterMode)
    {
        masterAnalyzer.update (proc);
        const auto& mblobs = masterAnalyzer.getBlobs();

        for (int i = 0; i < gibson::MasterAnalyzer::maxBlobs; ++i)
        {
            if (! mblobs[(size_t) i].active) continue;
            masterData[(size_t) i] = masterBlobToTrackData (mblobs[(size_t) i]);
            snaps[(size_t) i].active = true;
            snaps[(size_t) i].slot   = i;
            snaps[(size_t) i].data   = masterData[(size_t) i];
        }
        for (int i = gibson::MasterAnalyzer::maxBlobs; i < gibson::kMaxTracks; ++i)
            snaps[(size_t) i].active = false;
    }
    else
    {
        reader.readAll (snaps);
    }

    for (const auto& s : snaps)
    {
        if (! s.active || proc.hidden[(size_t) s.slot].load())
            continue;

        const bool grabbed = (s.slot == selectedSlot);
        updateBlobState (s.data, s.slot, dt, grabbed);
        const auto& st = states[(size_t) s.slot];

        const float db = juce::jlimit (stage::dbFloor, 0.0f, st.loudDb);
        Visible v;
        v.slot = s.slot;
        // Blob saisi : le pan suit la COMMANDE, donc le curseur, sans latence.
        v.x    = (grabbed ? s.data.ctrlPan : st.pan) * stage::panWidth;
        v.z    = juce::jmap (db, stage::dbFloor, 0.0f, stage::zQuiet, stage::zLoud);
        v.glow = juce::jmap (db, stage::dbFloor, 0.0f, 0.04f, 0.40f);
        v.d    = &s.data;

        // profondeur en espace camera, pour le tri de la transparence
        const float yC = st.centroid * stage::freqHeight;
        v.viewZ = view[2] * v.x + view[6] * yC + view[10] * v.z + view[14];
        vis[(size_t) nVis++] = v;
    }

    std::sort (vis.begin(), vis.begin() + nVis,
               [] (const Visible& a, const Visible& b) { return a.viewZ < b.viewZ; });

    // ========== 6. Une passe par blob, du fond vers l'avant ==================
    for (int i = 0; i < nVis; ++i)
    {
        const auto& v = vis[(size_t) i];
        uploadBlobMesh (v.slot);

        // Largeur stereo : etirement en X, compense en hauteur pour garder
        // une "masse" constante.
        const auto& stv = states[(size_t) v.slot];
        const float w  = stv.width;
        const float hy = 1.0f / std::sqrt (w);
        const float wz = 1.0f + (w - 1.0f) * 0.35f;
        const auto base = m4::mul (view,
                          m4::mul (m4::translate (v.x, 0.0f, v.z),
                                   m4::scale (w, hy, wz)));

        uGlow.set (v.glow);
        uSel.set (v.slot == selectedSlot ? 1.0f : 0.0f);
        uCol.set (v.d->colour[0], v.d->colour[1], v.d->colour[2], 0.90f);
        uView.setMatrix4 (base.data(), 1, false);
        drawBlobMesh (v.slot);
    }

    glDisableVertexAttribArray ((GLuint) posLoc);
    glDisableVertexAttribArray ((GLuint) normLoc);
    glBindBuffer (GL_ARRAY_BUFFER, 0);
    glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, 0);
}

//------------------------------------------------------------------------------
/** Intègre les données brutes du Sender vers un état lissé et arrondi.

    Trois traitements successifs :
      1. porte de bruit + fenêtre sur la bande utile (supprime les filaments
         parasites dans l'extrême-grave et l'extrême-aigu)
      2. flou fréquentiel gaussien (les pics deviennent des bosses rondes)
      3. lissage temporel asymétrique (monte vite, redescend lentement)
*/
gibson::TrackData Visualizer3D::masterBlobToTrackData (const gibson::MasterBlob& b)
{
    gibson::TrackData d;
    juce::String name = "Zone " + juce::String (b.id + 1);
    std::memset (d.name, 0, sizeof (d.name));
    std::memcpy (d.name, name.toRawUTF8(),
                 juce::jmin ((size_t) name.getNumBytesAsUTF8(), sizeof (d.name) - 1));
    d.colour[0] = b.colour.getFloatRed();
    d.colour[1] = b.colour.getFloatGreen();
    d.colour[2] = b.colour.getFloatBlue();
    d.pan  = b.pan;
    d.rms  = b.level;
    d.peak = b.level;
    d.correlation = juce::jlimit (0.0f, 1.0f, 2.0f - b.width);   // proxy (pas de phase en mono-magnitude)
    for (int i = 0; i < gibson::kNumBands; ++i)
        d.spectrum[i] = b.spectrum[(size_t) i];
    return d;
}

void Visualizer3D::updateBlobState (const gibson::TrackData& d, int slot, float dt, bool fast)
{
    auto& st = states[(size_t) slot];
    constexpr int N = gibson::kNumBands;

    // -- 1. Nettoyage : porte de bruit + fondu aux deux extrémités -----------
    std::array<float, N> clean {};
    const int lo = (int) (stage::bandLo * N);
    const int hi = (int) (stage::bandHi * N);
    const float fadeLo = juce::jmax (1.0f, stage::fadeLoFrac * (float) N);
    const float fadeHi = juce::jmax (1.0f, stage::fadeHiFrac * (float) N);

    for (int b = 0; b < N; ++b)
    {
        float v = d.spectrum[b];
        v = juce::jmax (0.0f, (v - stage::noiseFloor) / (1.0f - stage::noiseFloor));

        // fenêtre asymetrique : fondu bas court (le kick doit passer entier),
        // fondu haut plus doux (contre le souffle)
        float w = 1.0f;
        if (b < lo || b > hi) w = 0.0f;
        else
        {
            const float e = juce::jmin (1.0f,
                juce::jmin ((float) (b - lo) / fadeLo, (float) (hi - b) / fadeHi));
            w = 0.5f - 0.5f * std::cos (e * juce::MathConstants<float>::pi);
        }
        clean[(size_t) b] = v * w;
    }

    // -- 2. Flou gaussien fréquentiel (rondeur) ------------------------------
    std::array<float, N> blurred {};
    const int   radius = (int) std::ceil (stage::blurBands);
    const float sigma  = stage::blurBands * 0.5f;
    for (int b = 0; b < N; ++b)
    {
        float sum = 0.0f, wsum = 0.0f;
        for (int k = -radius; k <= radius; ++k)
        {
            const int j = b + k;
            if (j < 0 || j >= N) continue;
            const float w = std::exp (-(float) (k * k) / (2.0f * sigma * sigma));
            sum  += clean[(size_t) j] * w;
            wsum += w;
        }
        blurred[(size_t) b] = wsum > 0.0f ? sum / wsum : 0.0f;
    }

    // -- 3. Descripteurs globaux, ponderes en ENERGIE ------------------------
    // Les magnitudes sont en dB normalises (0..1 sur 70 dB). Pour situer la
    // MASSE du son, il faut revenir en puissance : 10^((n*70-70)/10). Sinon
    // les aigus faibles pesent presque autant que le fondamental et un kick
    // remonte a mi-hauteur au lieu de coller au sol.
    float energy = 0.0f, weighted = 0.0f;
    std::array<float, N> pw {};
    for (int b = 0; b < N; ++b)
    {
        const float p = std::pow (10.0f, blurred[(size_t) b] * 7.0f - 7.0f);
        pw[(size_t) b] = p;
        energy   += p;
        weighted += p * (float) b / (N - 1);
    }
    const float centroid = energy > 1.0e-6f ? weighted / energy : 0.5f;

    float variance = 0.0f;
    for (int b = 0; b < N; ++b)
    {
        const float t = (float) b / (N - 1) - centroid;
        variance += pw[(size_t) b] * t * t;
    }
    const float spread = energy > 1.0e-6f
                           ? juce::jlimit (0.04f, 0.45f, std::sqrt (variance / energy))
                           : 0.15f;

    // -- 4. Lissage temporel asymétrique -------------------------------------
    // Blob saisi -> constantes de temps 4x plus courtes : il suit la main.
    const float atk = fast ? 0.045f : stage::attack;
    const float rel = fast ? 0.120f : stage::release;
    auto glide = [dt, atk, rel] (float& cur, float target)
    {
        const float tau = target > cur ? atk : rel;
        cur += (target - cur) * juce::jmin (1.0f, dt / tau);
    };

    if (! st.init)      // première frame : on se cale directement sur la valeur
    {
        st.init = true;
        st.rms = d.rms; st.pan = d.pan;
        st.centroid = centroid; st.spread = spread;
        st.spec = blurred;
        st.energy = d.rms * d.rms; st.pkTrack = d.peak;
        st.loudDb = juce::Decibels::gainToDecibels (d.rms, -60.0f);
        st.width  = 1.0f;
        return;
    }

    glide (st.rms,      d.rms);
    glide (st.pan,      d.pan);
    glide (st.centroid, centroid);
    glide (st.spread,   spread);
    for (int b = 0; b < N; ++b)
        glide (st.spec[(size_t) b], blurred[(size_t) b]);

    // ---- 5. NIVEAU PERCU (et non mesure) ------------------------------------
    // a) Moyenne LONGUE en domaine energie : ce que l'oreille integre.
    //    Un signal stable accumule de l'energie ; un signal tres dynamique,
    //    fait de pics brefs, en accumule peu -> il paraitra plus petit.
    auto glideT = [dt] (float& cur, float target, float tauUp, float tauDown)
    {
        const float tau = target > cur ? tauUp : tauDown;
        cur += (target - cur) * juce::jmin (1.0f, dt / tau);
    };
    if (fast)  glideT (st.energy, d.rms * d.rms, 0.05f, 0.15f);  // saisi : vif
    else       glideT (st.energy, d.rms * d.rms, 0.15f, 0.55f);  // ~0.5 s
    glideT (st.pkTrack, d.peak,        0.05f, 0.60f);   // crete : rapide/lent

    const float loudRms = std::sqrt (juce::jmax (0.0f, st.energy));
    const float rmsDb   = juce::Decibels::gainToDecibels (loudRms, -60.0f);

    // b) Penalite de dynamique : facteur de crete (peak/RMS, en dB).
    //    Un kick tres dynamique (crete 18 dB) est percu moins fort qu'un kick
    //    compresse (crete 8 dB) au meme RMS -> on retranche une fraction de
    //    l'exces de crete au-dela de 9 dB.
    const float crestDb = juce::jlimit (0.0f, 24.0f,
        juce::Decibels::gainToDecibels (st.pkTrack / juce::jmax (1.0e-4f, loudRms), 0.0f));
    st.loudDb = juce::jlimit (-60.0f, 0.0f,
                              rmsDb - 0.30f * juce::jmax (0.0f, crestDb - 9.0f));

    // ---- 6. LARGEUR STEREO PERCUE -------------------------------------------
    //    correlation 1 (mono)  -> 0.60 : boule etroite, JAMAIS un trait
    //    correlation 0 (large) -> 1.55 : masse etalee
    const float wTarget = juce::jmap (juce::jlimit (0.0f, 1.0f, 1.0f - d.correlation),
                                      0.0f, 1.0f, 0.70f, 1.45f);
    glide (st.width, wTarget);

    // Le tilt applique deplace le blob DIRECTEMENT (pas via le centroide,
    // que la ponderation en energie rend trop stable pour ca).
    st.tiltCtrl = d.ctrlTilt;
}

//------------------------------------------------------------------------------
/** Construit un blob fermé : ellipsoïde centrée sur le centre de gravité
    spectral, dont la hauteur suit l'étalement et le rayon le niveau RMS.
    Le spectre ne fait que moduler légèrement le profil — c'est ce qui donne
    une masse ronde plutôt qu'un filet de bandes juxtaposées.

    Rayon nul aux deux pôles : la surface se referme, donc pas de tube ouvert.
*/
void Visualizer3D::uploadBlobMesh (int slot)
{
    constexpr int rows = stage::profileRows;
    constexpr int segs = stage::radialSegs;
    constexpr int N    = gibson::kNumBands;

    const auto& st = states[(size_t) slot];

    auto& gpu = blobs[(size_t) slot];
    if (gpu.vbo == 0) glGenBuffers (1, &gpu.vbo);
    if (gpu.ibo == 0) glGenBuffers (1, &gpu.ibo);

    // Taille globale d'après le niveau PERCU (moyenne longue, penalise par
    // la dynamique) : un son stabilise parait plus gros qu'un son en pics.
    const float size   = juce::jmap (juce::jlimit (stage::dbFloor, 0.0f, st.loudDb),
                                     stage::dbFloor, 0.0f, stage::sizeMin, stage::sizeMax);
    const float halfH  = juce::jmap (st.spread, 0.04f, 0.45f,
                                     stage::heightMin, stage::heightMax);
    const float yCentre = juce::jlimit (0.03f, 0.97f,
                              st.centroid + st.tiltCtrl * 0.045f)
                            * stage::freqHeight;

    // Profil : rayon(t) pour t dans [-1, +1] le long de l'axe vertical
    auto profileAt = [&] (float t) -> float
    {
        t = juce::jlimit (-1.0f, 1.0f, t);
        const float ellipse = std::sqrt (juce::jmax (0.0f, 1.0f - t * t));

        // modulation douce par le spectre autour du centre de gravité
        const float f  = juce::jlimit (0.0f, 1.0f, st.centroid + t * st.spread);
        const int   bi = juce::jlimit (0, N - 1, (int) std::round (f * (N - 1)));
        const float sp = st.spec[(size_t) bi];

        // Ondulation organique tres legere, dephasee par piste : le blob
        // "vit" meme sur une note tenue, sans jamais trembler.
        const float wob = 1.0f + 0.025f * std::sin (animTime * 1.6f
                                                    + (float) slot * 2.1f
                                                    + t * 3.0f);

        return size * ellipse * wob
                    * (1.0f - stage::detail + stage::detail * (0.5f + sp));
    };

    vertexScratch.clear();
    vertexScratch.reserve ((size_t) rows * (segs + 1) * 6);

    for (int r = 0; r < rows; ++r)
    {
        const float t   = -1.0f + 2.0f * (float) r / (rows - 1);
        const float y   = yCentre + t * halfH;
        const float rad = profileAt (t);

        // pente du profil pour la normale (différences centrées)
        const float dtStep = 2.0f / (rows - 1);
        const float dR = (profileAt (t + dtStep) - profileAt (t - dtStep))
                           / (2.0f * dtStep * halfH);

        for (int a = 0; a <= segs; ++a)
        {
            const float ang = juce::MathConstants<float>::twoPi * (float) a / segs;
            const float cx = std::cos (ang), sz = std::sin (ang);

            float nx = cx, ny = -dR, nz = sz;
            const float invLen = 1.0f / juce::jmax (1.0e-4f,
                                     std::sqrt (nx*nx + ny*ny + nz*nz));

            vertexScratch.insert (vertexScratch.end(),
                { cx * rad, y, sz * rad,
                  nx * invLen, ny * invLen, nz * invLen });
        }
    }

    if (indexScratch.empty())
    {
        indexScratch.reserve ((size_t) (rows - 1) * segs * 6);
        for (int r = 0; r < rows - 1; ++r)
            for (int a = 0; a < segs; ++a)
            {
                const auto i0 = (uint32_t) (r * (segs + 1) + a);
                const auto i1 = i0 + 1;
                const auto i2 = i0 + (uint32_t) (segs + 1);
                const auto i3 = i2 + 1;
                indexScratch.insert (indexScratch.end(), { i0, i2, i1,  i1, i2, i3 });
            }
    }

    glBindBuffer (GL_ARRAY_BUFFER, gpu.vbo);
    glBufferData (GL_ARRAY_BUFFER,
                  (GLsizeiptr) (vertexScratch.size() * sizeof (float)),
                  vertexScratch.data(), GL_STREAM_DRAW);

    if (gpu.indexCount == 0)
    {
        glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, gpu.ibo);
        glBufferData (GL_ELEMENT_ARRAY_BUFFER,
                      (GLsizeiptr) (indexScratch.size() * sizeof (uint32_t)),
                      indexScratch.data(), GL_STATIC_DRAW);
        gpu.indexCount = (int) indexScratch.size();
    }
}

//------------------------------------------------------------------------------
void Visualizer3D::drawBlobMesh (int slot)
{
    auto& gpu = blobs[(size_t) slot];
    if (gpu.vbo == 0 || gpu.indexCount == 0)
        return;

    glBindBuffer (GL_ARRAY_BUFFER, gpu.vbo);
    glBindBuffer (GL_ELEMENT_ARRAY_BUFFER, gpu.ibo);

    const GLint posLoc  = glGetAttribLocation (shader->getProgramID(), "position");
    const GLint normLoc = glGetAttribLocation (shader->getProgramID(), "normal");
    glVertexAttribPointer ((GLuint) posLoc,  3, GL_FLOAT, GL_FALSE, 6 * sizeof (float), (void*) 0);
    glVertexAttribPointer ((GLuint) normLoc, 3, GL_FLOAT, GL_FALSE, 6 * sizeof (float),
                           (void*) (3 * sizeof (float)));

    glDrawElements (GL_TRIANGLES, gpu.indexCount, GL_UNSIGNED_INT, nullptr);
}

//------------------------------------------------------------------------------
// Camera + saisie des blobs
//------------------------------------------------------------------------------
void Visualizer3D::computeCamera (std::array<float,16>& proj,
                                  std::array<float,16>& view) const
{
    const float aspect = (float) getWidth() / juce::jmax (1.0f, (float) getHeight());
    proj = m4::perspective (50.0f, aspect, 1.0f, 120.0f);
    view = m4::mul (m4::translate (0.0f, -3.5f, -camDist),
           m4::mul (m4::rotX (camPitch), m4::rotY (camYaw)));
}

/** Blob sous le curseur ? Projette chaque centre a l'ecran et compare au
    rayon apparent. Retourne le slot, ou -1. */
int Visualizer3D::pickBlobAt (juce::Point<float> p, float* outViewW)
{
    std::array<float,16> proj, view;
    computeCamera (proj, view);
    const float W = (float) getWidth(), H = (float) getHeight();
    const float f = proj[5];

    int   best = -1;
    float bestDist = 1.0e9f;

    for (int i = 0; i < gibson::kMaxTracks; ++i)
    {
        if (! snaps[(size_t) i].active || proc.hidden[(size_t) i].load())
            continue;
        const auto& st = states[(size_t) i];
        if (! st.init) continue;

        const float x = st.pan * stage::panWidth;
        const float y = juce::jlimit (0.03f, 0.97f,
                            st.centroid + st.tiltCtrl * 0.045f) * stage::freqHeight;
        const float dbp = juce::jlimit (stage::dbFloor, 0.0f, st.loudDb);
        const float z = juce::jmap (dbp, stage::dbFloor, 0.0f,
                                    stage::zQuiet, stage::zLoud);

        // centre en espace camera
        const float vx = view[0]*x + view[4]*y + view[8]*z  + view[12];
        const float vy = view[1]*x + view[5]*y + view[9]*z  + view[13];
        const float vz = view[2]*x + view[6]*y + view[10]*z + view[14];
        const float wClip = -vz;
        if (wClip < 1.0f) continue;                 // derriere la camera

        const float aspect = W / juce::jmax (1.0f, H);
        const float sx = ((f / aspect) * vx / wClip * 0.5f + 0.5f) * W;
        const float sy = (1.0f - (f * vy / wClip * 0.5f + 0.5f)) * H;

        const float size = juce::jmap (dbp, stage::dbFloor, 0.0f,
                                       stage::sizeMin, stage::sizeMax) * st.width;
        const float screenR = size * f / wClip * H * 0.5f;

        const float d = p.getDistanceFrom ({ sx, sy });
        if (d < screenR * 1.25f + 10.0f && d < bestDist)
        {
            bestDist = d;
            best = i;
            if (outViewW) *outViewW = wClip;
        }
    }
    return best;
}

void Visualizer3D::mouseDown (const juce::MouseEvent& e)
{
    lastMouse  = e.position;
    dragOrigin = e.position;

    float vw = 10.0f;
    const int hit = pickBlobAt (e.position, &vw);

    if (hit >= 0)
    {
        selectedSlot = hit;
        grabViewW    = vw;
        const auto& d = snaps[(size_t) hit].data;   // valeurs de depart
        startPan    = d.ctrlPan;
        startTilt   = d.ctrlTilt;
        startGainDb = d.ctrlGainDb;
        dragMode = e.mods.isShiftDown() || e.mods.isRightButtonDown()
                     ? Drag::volumeBlob : Drag::moveBlob;
    }
    else
    {
        selectedSlot = -1;                          // clic dans le vide = camera
        dragMode = Drag::orbit;
    }
}

void Visualizer3D::mouseDrag (const juce::MouseEvent& e)
{
    const auto delta      = e.position - lastMouse;
    const auto totalDelta = e.position - dragOrigin;
    lastMouse = e.position;

    if (dragMode == Drag::orbit)
    {
        camYaw   += delta.x * 0.008f;
        camPitch  = juce::jlimit (-0.2f, 1.35f, camPitch + delta.y * 0.008f);
        return;
    }

    if (selectedSlot < 0) return;
    const auto& d = snaps[(size_t) selectedSlot].data;

    if (dragMode == Drag::volumeBlob)
    {
        // "Ramener vers soi" (glisser vers le bas) = plus fort
        const float g = juce::jlimit (-60.0f, 12.0f,
                                      startGainDb + totalDelta.y * 0.12f);
        reader.sendControl (selectedSlot, g, d.ctrlPan, d.ctrlTilt, d.ctrlWidth);
        return;
    }

    // moveBlob : X ecran -> pan (a l'echelle de la profondeur du blob),
    //            Y ecran -> tilt spectral
    std::array<float,16> proj, view;
    computeCamera (proj, view);
    const float f = proj[5];
    const float aspect = (float) getWidth() / juce::jmax (1.0f, (float) getHeight());
    const float worldPerPixX = 2.0f * grabViewW * aspect
                                 / (f * juce::jmax (1.0f, (float) getWidth()));

    const float pan  = juce::jlimit (-1.0f, 1.0f,
                         startPan + totalDelta.x * worldPerPixX / stage::panWidth);
    const float tilt = juce::jlimit (-6.0f, 6.0f,
                         startTilt - totalDelta.y * 0.055f);

    reader.sendControl (selectedSlot, d.ctrlGainDb, pan, tilt, d.ctrlWidth);
}

void Visualizer3D::mouseUp (const juce::MouseEvent&)
{
    if (dragMode != Drag::orbit)
        dragMode = Drag::none;      // la selection reste, pour la molette
}

void Visualizer3D::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& w)
{
    if (selectedSlot >= 0 && snaps[(size_t) selectedSlot].active)
    {
        // Blob saisi : la molette regle la LARGEUR stereo
        const auto& d = snaps[(size_t) selectedSlot].data;
        const float width = juce::jlimit (0.0f, 2.0f, d.ctrlWidth + w.deltaY * 1.5f);
        reader.sendControl (selectedSlot, d.ctrlGainDb, d.ctrlPan, d.ctrlTilt, width);
        return;
    }
    camDist = juce::jlimit (5.0f, 45.0f, camDist - w.deltaY * 4.0f);
}

//==============================================================================
// ReceiverEditor
//==============================================================================
ReceiverEditor::ReceiverEditor (ReceiverProcessor& p)
    : AudioProcessorEditor (p), proc (p), visualizer (p)
{
    cachedPath = gibson::MixReader::getPath();

    addAndMakeVisible (visualizer);
    addAndMakeVisible (trackPanel);
    addAndMakeVisible (testButton);

    testButton.onClick = [this]
    {
        testActive = ! testActive;
        testButton.setButtonText (testActive ? "Arreter la piste TEST"
                                             : "Injecter une piste TEST");
        if (! testActive)
            testWriter.release();
    };
    addAndMakeVisible (modeButton);

    modeButton.onClick = [this]
    {
        const bool toMaster = ! visualizer.isMasterMode();
        visualizer.setMasterMode (toMaster);
        modeButton.setButtonText (toMaster ? "Mode : Master (bus complet)"
                                           : "Mode : Pistes (Senders)");
    };

    // --- Bandeau de reglage du blob selectionne ------------------------------
    auto setupSlider = [this] (juce::Slider& s, juce::Label& l, const char* txt,
                               double lo, double hi, double def)
    {
        s.setSliderStyle (juce::Slider::LinearHorizontal);
        s.setTextBoxStyle (juce::Slider::TextBoxRight, false, 52, 16);
        s.setRange (lo, hi, 0.0);
        s.setValue (def, juce::dontSendNotification);
        s.onValueChange = [this]
        {
            const int sel = visualizer.getSelectedSlot();
            if (sel < 0) return;
            visualizer.reader.sendControl (sel,
                (float) sGain.getValue(),  (float) sPan.getValue(),
                (float) sTilt.getValue(),  (float) sWidth.getValue());
        };
        addChildComponent (s);          // visible seulement si selection
        l.setText (txt, juce::dontSendNotification);
        l.setFont (juce::Font (11.0f));
        l.setColour (juce::Label::textColourId, juce::Colours::white.withAlpha (0.6f));
        addChildComponent (l);
    };
    setupSlider (sGain,  lGain,  "Gain",  -60.0, 12.0, 0.0);
    setupSlider (sPan,   lPan,   "Pan",    -1.0,  1.0, 0.0);
    setupSlider (sTilt,  lTilt,  "Tilt",   -6.0,  6.0, 0.0);
    setupSlider (sWidth, lWidth, "Width",   0.0,  2.0, 1.0);

    setResizable (true, true);
    setResizeLimits (640, 460, 4096, 2160);
    setSize (960, 660);
    startTimerHz (15);
}

ReceiverEditor::~ReceiverEditor()
{
    testWriter.release();
}

void ReceiverEditor::paint (juce::Graphics& g)
{
    g.fillAll (juce::Colour (0xff181b20));
    g.setColour (juce::Colours::white.withAlpha (0.8f));
    g.setFont (14.0f);
    g.drawText ("PISTES", getWidth() - 180, 8, 160, 20, juce::Justification::left);

    // ---- Bandeau de diagnostic (bande réservée : jamais recouvert par le GL)
    auto f = footerBounds.reduced (10, 1);
    g.setFont (11.0f);

    const bool ipcOk = visualizer.reader.isAttached();
    const auto glSt  = visualizer.getGLStatus();
    const bool glOk  = (glSt == "OK");

    g.setColour (ipcOk ? juce::Colours::limegreen : juce::Colours::orangered);
    g.drawText (ipcOk ? "IPC: connecte"
                      : "IPC: ECHEC - " + visualizer.reader.getError(),
                f.removeFromTop (14), juce::Justification::left);

    g.setColour (glOk ? juce::Colours::limegreen : juce::Colours::orangered);
    g.drawText ("GL: " + glSt, f.removeFromTop (14), juce::Justification::left);

    g.setColour (juce::Colours::white.withAlpha (0.45f));
    juce::String modeTxt = visualizer.isMasterMode()
        ? "Mode Master : analyse directe du bus (aucun Sender requis)"
        : "Pistes actives: " + juce::String (rows.size()) + "   |   " + cachedPath;
    g.drawText (modeTxt, f.removeFromTop (14), juce::Justification::left);

    g.setColour (juce::Colours::white.withAlpha (0.55f));
    g.drawText ("glisser: cotes = pan, haut/bas = tilt  |  Maj+glisser: avancer/reculer"
                " (volume)  |  molette: largeur  |  vide: camera",
                f, juce::Justification::left);

    // --- Bande de reglage ----------------------------------------------------
    g.setColour (juce::Colour (0xff14171d));
    g.fillRect (controlBounds);
    g.setColour (juce::Colours::white.withAlpha (0.08f));
    g.drawHorizontalLine (controlBounds.getY(), 0.0f, (float) getWidth());

    if (visualizer.isMasterMode())
    {
        g.setColour (juce::Colours::white.withAlpha (0.35f));
        g.setFont (12.0f);
        g.drawText ("Mode Master : visualisation seule (pas de blob a saisir)",
                    controlBounds, juce::Justification::centred);
    }
    else if (visualizer.getSelectedSlot() >= 0)
    {
        g.setColour (selColour);
        g.fillEllipse ((float) controlBounds.getX() + 12.0f,
                       (float) controlBounds.getCentreY() - 5.0f, 10.0f, 10.0f);
        g.setColour (juce::Colours::white.withAlpha (0.85f));
        g.setFont (13.0f);
        g.drawText (selName, controlBounds.getX() + 28, controlBounds.getY(),
                    104, controlBounds.getHeight(), juce::Justification::centredLeft);
    }
    else
    {
        g.setColour (juce::Colours::white.withAlpha (0.35f));
        g.setFont (12.0f);
        g.drawText ("Cliquez un blob pour le regler ici",
                    controlBounds, juce::Justification::centred);
    }
}

void ReceiverEditor::resized()
{
    auto area = getLocalBounds();

    auto right = area.removeFromRight (190);
    right.removeFromTop (34);                                    // titre "PISTES"
    testButton.setBounds (right.removeFromBottom (44).reduced (8, 8));
    modeButton.setBounds (right.removeFromBottom (44).reduced (8, 8));
    trackPanel.setBounds (right.reduced (8, 0));

    footerBounds  = area.removeFromBottom (60);                  // bande diagnostic
    controlBounds = area.removeFromBottom (52);                  // reglages du blob
    visualizer.setBounds (area);

    // 4 sliders horizontaux : [nom piste][Gain][Pan][Tilt][Width]
    auto cb = controlBounds.reduced (10, 6);
    cb.removeFromLeft (130);                                     // zone nom
    const int sw = cb.getWidth() / 4;
    juce::Slider* ss[] = { &sGain, &sPan, &sTilt, &sWidth };
    juce::Label*  ll[] = { &lGain, &lPan, &lTilt, &lWidth };
    for (int i = 0; i < 4; ++i)
    {
        auto cell = cb.removeFromLeft (sw).reduced (6, 0);
        ll[i]->setBounds (cell.removeFromLeft (34));
        ss[i]->setBounds (cell);
    }

    int y = 0;
    for (auto& r : rows)
    {
        if (r.toggle) r.toggle->setBounds (0, y, trackPanel.getWidth(), 26);
        y += 28;
    }
}

//------------------------------------------------------------------------------
/** Piste synthétique : bosse spectrale mobile + pan/volume animés.
    Si elle apparaît à l'écran, TOUT le pipeline Receiver fonctionne
    (mémoire partagée, lecture, panneau, rendu) — le problème serait
    alors côté Sender uniquement. */
void ReceiverEditor::publishTestTrack()
{
    if (! testWriter.isAttached() && ! testWriter.attach())
        return;

    testPhase += 1.0 / 15.0;

    gibson::TrackData d;
    std::memcpy (d.name, "TEST", 5);
    d.colour[0] = 1.0f; d.colour[1] = 0.55f; d.colour[2] = 0.1f;

    d.pan  = 0.6f  * (float) std::sin (testPhase * 0.5);
    d.rms  = 0.28f + 0.20f * (float) std::sin (testPhase * 1.3);
    d.peak = d.rms;
    d.correlation = 1.0f;

    const float centre = 0.5f + 0.4f * (float) std::sin (testPhase * 0.35);
    for (int b = 0; b < gibson::kNumBands; ++b)
    {
        const float xNorm = (float) b / (gibson::kNumBands - 1);
        const float t     = (xNorm - centre) / 0.08f;
        d.spectrum[b]     = 0.85f * std::exp (-t * t);
    }

    testWriter.publish (d);
}

//------------------------------------------------------------------------------
void ReceiverEditor::timerCallback()
{
    testButton.setVisible (! visualizer.isMasterMode());

    if (visualizer.isMasterMode())
    {
        rows.clear();
        repaint (footerBounds);
        repaint (controlBounds);
        return;
    }

    // Reconnexion IPC automatique (~toutes les 2 s si échec)
    if (! visualizer.reader.isAttached() && --ipcRetryCountdown <= 0)
    {
        visualizer.reader.attach();
        ipcRetryCountdown = 30;
    }

    if (testActive)
        publishTestTrack();

    // ---- Reconstruction du panneau si la liste des pistes a changé ----------
    std::array<gibson::MixReader::Snapshot, gibson::kMaxTracks> panelSnaps;
    visualizer.reader.readAll (panelSnaps);

    bool changed = (rows.size() != (size_t) std::count_if (panelSnaps.begin(), panelSnaps.end(),
                        [] (const auto& s) { return s.active; }));

    if (! changed)
    {
        size_t i = 0;
        for (const auto& s : panelSnaps)
        {
            if (! s.active) continue;

            if (i >= rows.size())
            { changed = true; break; }

            const auto liveColour = juce::Colour::fromFloatRGBA (
                s.data.colour[0], s.data.colour[1], s.data.colour[2], 1.0f);

            // On compare AUSSI la couleur : sans ca, changer la pastille dans
            // un Sender ne mettait jamais a jour le nom dans cette liste.
            if (rows[i].slot != s.slot
                || rows[i].colour != liveColour
                || rows[i].toggle->getButtonText()
                     != juce::String (juce::CharPointer_UTF8 (s.data.name)))
            { changed = true; break; }

            ++i;
        }
    }

    if (changed)
    {
        rows.clear();
        for (const auto& s : panelSnaps)
        {
            if (! s.active) continue;

            TrackRow r;
            r.slot   = s.slot;
            r.colour = juce::Colour::fromFloatRGBA (s.data.colour[0], s.data.colour[1],
                                                    s.data.colour[2], 1.0f);
            r.toggle = std::make_unique<juce::ToggleButton> (
                           juce::String (juce::CharPointer_UTF8 (s.data.name)));
            r.toggle->setToggleState (! proc.hidden[(size_t) s.slot].load(),
                                      juce::dontSendNotification);
            r.toggle->setColour (juce::ToggleButton::textColourId, r.colour);
            r.toggle->setColour (juce::ToggleButton::tickColourId, r.colour);

            const int slot = s.slot;
            auto* self = this;
            r.toggle->onClick = [self, slot]
            {
                for (auto& row : self->rows)
                    if (row.slot == slot)
                        self->proc.hidden[(size_t) slot].store (! row.toggle->getToggleState());
            };

            trackPanel.addAndMakeVisible (*r.toggle);
            rows.push_back (std::move (r));
        }
        resized();
    }

    // ---- Bandeau de reglage : suit la selection -----------------------------
    const int sel = visualizer.getSelectedSlot();
    const bool hasSel = sel >= 0 && panelSnaps[(size_t) sel].active;

    for (auto* comp : std::initializer_list<juce::Component*>
             { &sGain, &sPan, &sTilt, &sWidth, &lGain, &lPan, &lTilt, &lWidth })
        comp->setVisible (hasSel);

    if (hasSel)
    {
        const auto& d = panelSnaps[(size_t) sel].data;
        selName   = juce::String (juce::CharPointer_UTF8 (d.name));
        selColour = juce::Colour::fromFloatRGBA (d.colour[0], d.colour[1],
                                                 d.colour[2], 1.0f);

        // Ne pas ecraser un slider que l'utilisateur est en train de tenir
        auto sync = [] (juce::Slider& s, float v)
        {
            if (! s.isMouseButtonDown())
                s.setValue (v, juce::dontSendNotification);
        };
        sync (sGain,  d.ctrlGainDb);
        sync (sPan,   d.ctrlPan);
        sync (sTilt,  d.ctrlTilt);
        sync (sWidth, d.ctrlWidth);
    }

    repaint (footerBounds);
    repaint (controlBounds);
}

//==============================================================================
juce::AudioProcessorEditor* ReceiverProcessor::createEditor()
{
    return new ReceiverEditor (*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new ReceiverProcessor();
}
