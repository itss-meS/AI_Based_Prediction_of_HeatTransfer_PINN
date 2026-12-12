# Material data

`materials.csv` is the material table the code uses. The notebook loads it when it runs and never changes it.

## Columns

| Column | Meaning | Unit | Required |
|---|---|---|---|
| `material` | Name. Keep the seven existing names (Copper, Aluminium, Steel, Concrete, Glass, Water, Air) so the values replace the starter ones. New names are added. | | yes |
| `k` | Thermal conductivity | W/(m K) | yes |
| `rho` | Density | kg/m^3 | yes |
| `cp` | Specific heat | J/(kg K) | yes |
| `alpha` | k / (rho * cp), for your own check. The code recomputes it. | m^2/s | no |
| `source` | Where the numbers came from: a link, or book and page | | yes, please |

Rules for the number columns: plain numbers only. No units in the cell, no text, a dot for decimals (`0.026`, not `0,026`), no empty cells.
Extra columns (for example `temperature_C` or `notes`) are allowed and ignored.

## Example

```
material,k,rho,cp,alpha,source
Copper,401,8960,385,1.1625e-04,https://example.org/table-of-properties
```

## Check it before pushing

From the repository folder, in the virtual environment:

```
python -c "from thermopinn import materials as m; print(m.use_csv('data/materials.csv'), 'materials loaded')"
```

It prints the number of materials, or a message with the line, material and column of the first mistake.
