import java.awt.geom.Point2D;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;

/**
 * Dumps the phase diagrams the Java BinaryApplet draws for its predefined
 * examples, as JSON on stdout: every P-T track (univariant, coincidence,
 * critical) with the applet's per-point stability flag, and the stable
 * sequence along isobaric T-X sections.
 *
 * The P-T tracks are computed exactly as TP_Panel.update does, on the applet's
 * default window (P 1-20000 bar, T 298.15-4000 K) with the pixel size of its
 * 608-pixel plot area. TrackCollection holds each traced branch once per
 * border seed, so identical tracks are written once.
 *
 * All values are in the applet's native units: pressure in bar, T in K.
 */
public class DumpDiagrams {

    // Phase counts of examples 1..10, mirroring BinaryApplet.setPhases.
    static final int[] N_PHASES = {1, 2, 2, 2, 2, 3, 3, 4, 4, 6};

    static final double P_MIN = 1.0, T_MIN = 298.15, P_MAX = 20000.0, T_MAX = 4000.0;
    static final double N_PIXELS = 608.0;

    static final double[] SECTION_P = {1.0, 1000.0, 5000.0, 7601.0, 10000.0, 20000.0};
    static final double SECTION_DT = 10.0;

    static PrintStream out = System.out;

    public static void main(String[] args) {
        double pw = (P_MAX - P_MIN) / N_PIXELS;
        double ph = (T_MAX - T_MIN) / N_PIXELS;
        out.println("{");
        out.println("  \"window\": {\"P_min\": " + P_MIN + ", \"T_min\": " + T_MIN
                    + ", \"P_max\": " + P_MAX + ", \"T_max\": " + T_MAX
                    + ", \"pixel_width\": " + pw + ", \"pixel_height\": " + ph + "},");
        out.println("  \"section_P\": " + array(SECTION_P) + ",");
        out.println("  \"section_dT\": " + SECTION_DT + ",");
        out.println("  \"examples\": [");
        for (int e = 1; e <= 10; e++) {
            PhaseCollection PC = new PhaseCollection();
            for (int p = 0; p < N_PHASES[e - 1]; p++) PC.add(Phase.getPredefinedPhase(e, p));

            out.println("    {");
            out.println("      \"example\": " + e + ",");
            Univariant u = new Univariant();
            u.update(PC, P_MIN, T_MIN, P_MAX, T_MAX, pw, ph);
            out.println("      \"univariant\": " + tracks(u.trackList, 3) + ",");
            Coincidence c = new Coincidence();
            c.update(PC, P_MIN, T_MIN, P_MAX, T_MAX, pw, ph);
            out.println("      \"coincidence\": " + tracks(c.trackList, 2) + ",");
            Critical k = new Critical();
            k.update(PC, P_MIN, T_MIN, P_MAX, T_MAX);
            out.println("      \"critical\": " + tracks(k.trackList, 1) + ",");
            out.println("      \"sections\": " + sections(PC));
            out.println(e < 10 ? "    }," : "    }");
        }
        out.println("  ]");
        out.println("}");
    } // end of main

    /** Tracks with their phase names; Java flags a stable point by a negative T. */
    static String tracks(TrackCollection tc, int nPhase) {
        List<String> seen = new ArrayList<String>();
        if (tc.list != null) {
            for (int i = 0; i + nPhase < tc.list.size(); i += nPhase + 1) {
                Track track = (Track) tc.list.get(i);
                StringBuilder s = new StringBuilder("{\"phases\": [");
                for (int j = 1; j <= nPhase; j++) {
                    s.append(j > 1 ? ", " : "").append('"')
                     .append(((Phase) tc.list.get(i + j)).name).append('"');
                }
                StringBuilder P = new StringBuilder(), T = new StringBuilder(), st = new StringBuilder();
                for (int j = 0; j < track.n; j++) {
                    Point2D.Double pt = track.getPoint(j);
                    String sep = j > 0 ? ", " : "";
                    P.append(sep).append(Math.abs(pt.x));
                    T.append(sep).append(Math.abs(pt.y));
                    st.append(sep).append(pt.y < 0.0);
                }
                s.append("], \"P\": [").append(P).append("], \"T\": [").append(T)
                 .append("], \"stable\": [").append(st).append("]}");
                if (!seen.contains(s.toString())) seen.add(s.toString());
            }
        }
        return "[" + String.join(",\n        ", seen) + "]";
    } // end of tracks

    /** Stable sequence at each T along each isobar in SECTION_P. */
    static String sections(PhaseCollection PC) {
        List<String> rows = new ArrayList<String>();
        for (double P : SECTION_P) {
            for (double T = T_MIN; T <= T_MAX + 1e-9; T += SECTION_DT) {
                PC.update(P, T);
                TangentCollection TC = new TangentCollection();
                Sequence seq = new Sequence();
                Tangent.collectCommonTangent(TC, PC);
                seq.findStability(PC, TC);
                StringBuilder s = new StringBuilder("{\"P\": " + P + ", \"T\": " + T + ", \"fields\": [");
                for (int i = 0; i < seq.nPoint; i++) {
                    Object o = seq.stable.get(i);
                    double x = seq.point.get(i).doubleValue();
                    s.append(i > 0 ? ", " : "");
                    if (o instanceof Tangent) {
                        Tangent t = (Tangent) o;
                        s.append("[\"").append(t.Ph1.name).append("\", \"").append(t.Ph2.name)
                         .append("\", ").append(t.x1).append(", ").append(t.x2).append("]");
                    } else {
                        s.append("[\"").append(((Phase) o).name).append("\", ").append(x).append("]");
                    }
                }
                rows.add(s.append("]}").toString());
            }
        }
        return "[" + String.join(",\n        ", rows) + "]";
    } // end of sections

    static String array(double[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) sb.append(i > 0 ? ", " : "").append(a[i]);
        return sb.append("]").toString();
    } // end of array
} // end of class DumpDiagrams
