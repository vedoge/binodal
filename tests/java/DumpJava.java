import java.io.PrintStream;

/**
 * Dumps the predefined examples of the Java BinaryApplet, together with
 * reference values of every thermodynamic quantity the Python port
 * reimplements, as JSON on stdout.
 *
 * Compile and run against the applet's compiled classes:
 *
 *   javac -cp <BinaryApplet>/build/classes -d <out> tests/java/DumpJava.java
 *   java  -cp <BinaryApplet>/build/classes:<out> DumpJava > tests/data/java_reference.json
 *
 * All values are in the applet's native units: pressure in bar, volume in
 * J/bar, energies in J/mol. The Python side converts to SI.
 */
public class DumpJava {

    // Phase counts of examples 1..10, mirroring BinaryApplet.setPhases.
    static final int[] N_PHASES = {1, 2, 2, 2, 2, 3, 3, 4, 4, 6};

    static final double[] P_GRID = {1.0, 100.0, 1000.0, 5000.0, 20000.0};
    static final double[] T_GRID = {298.15, 500.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0};
    static final double[] X_GRID = {0.0, 0.05, 0.2, 0.37, 0.5, 0.63, 0.8, 0.95, 1.0};

    static PrintStream out = System.out;

    public static void main(String[] args) {
        out.println("{");
        out.println("  \"R\": " + Phase.R + ",");
        out.println("  \"Pr\": " + Component.Pr + ",");
        out.println("  \"Tr\": " + Component.Tr + ",");
        out.println("  \"P_grid\": " + array(P_GRID) + ",");
        out.println("  \"T_grid\": " + array(T_GRID) + ",");
        out.println("  \"X_grid\": " + array(X_GRID) + ",");
        out.println("  \"examples\": [");

        for (int e = 1; e <= 10; e++) {
            dumpExample(e);
            out.println(e < 10 ? "    }," : "    }");
        }

        out.println("  ]");
        out.println("}");
    } // end of main

    static void dumpExample(int e) {
        out.println("    {");
        out.println("      \"example\": " + e + ",");
        out.println("      \"phases\": [");

        int n = N_PHASES[e - 1];
        for (int p = 0; p < n; p++) {
            dumpPhase(Phase.getPredefinedPhase(e, p), p < n - 1);
        }

        out.println("      ]");
    } // end of dumpExample

    static void dumpPhase(Phase ph, boolean more) {
        out.println("        {");
        out.println("          \"name\": \"" + ph.name + "\",");
        out.println("          \"w\": " + ph.w + ",");
        out.println("          \"c1\": " + component(ph.c1) + ",");
        out.println("          \"c2\": " + component(ph.c2) + ",");
        out.println("          \"points\": [");

        boolean firstPoint = true;
        for (double P : P_GRID) {
            for (double T : T_GRID) {
                if (!firstPoint) out.println(",");
                firstPoint = false;
                ph.update(P, T);
                out.println("            {");
                out.println("              \"P\": " + P + ", \"T\": " + T + ",");
                out.println("              \"c1\": " + componentValues(ph.c1, P, T) + ",");
                out.println("              \"c2\": " + componentValues(ph.c2, P, T) + ",");
                out.println("              \"G\":    " + phaseValues(ph, P, T, 'G') + ",");
                out.println("              \"dG\":   " + phaseValues(ph, P, T, 'd') + ",");
                out.println("              \"d2G\":  " + phaseValues(ph, P, T, '2') + ",");
                out.println("              \"Mu1\":  " + phaseValues(ph, P, T, '1') + ",");
                out.println("              \"Mu2\":  " + phaseValues(ph, P, T, 'm') + ",");
                out.println("              \"V\":    " + phaseValues(ph, P, T, 'V') + ",");
                out.println("              \"S\":    " + phaseValues(ph, P, T, 'S') + ",");
                out.println("              \"H\":    " + phaseValues(ph, P, T, 'H'));
                out.print  ("            }");
            }
        }
        out.println();
        out.println("          ]");
        out.println(more ? "        }," : "        }");
    } // end of dumpPhase

    static String component(Component c) {
        return "{\"H0\": " + c.H0 + ", \"S0\": " + c.S0
             + ", \"k\": " + array(c.k) + ", \"v\": " + array(c.v) + "}";
    } // end of component

    static String componentValues(Component c, double P, double T) {
        return "{\"Cp\": " + c.Cp(T) + ", \"V\": " + c.V(P, T) + ", \"S\": " + c.S(P, T)
             + ", \"H\": " + c.H(P, T) + ", \"G0\": " + c.G0(P, T) + "}";
    } // end of componentValues

    static String phaseValues(Phase ph, double P, double T, char which) {
        double[] y = new double[X_GRID.length];
        for (int i = 0; i < X_GRID.length; i++) {
            double x = X_GRID[i];
            switch (which) {
                case 'G': y[i] = ph.G(x);      break;
                case 'd': y[i] = ph.dG(x);     break;
                case '2': y[i] = ph.d2G(x);    break;
                case '1': y[i] = ph.Mu1(x);    break;
                case 'm': y[i] = ph.Mu2(x);    break;
                case 'V': y[i] = ph.V(P, T, x); break;
                case 'S': y[i] = ph.S(P, T, x); break;
                case 'H': y[i] = ph.H(P, T, x); break;
                default:  y[i] = Double.NaN;
            }
        }
        return array(y);
    } // end of phaseValues

    static String array(double[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(a[i]);
        }
        return sb.append("]").toString();
    } // end of array
} // end of class DumpJava
