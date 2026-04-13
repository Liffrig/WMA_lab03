#!/usr/bin/env bash
# Launcher dla lab3_s26701.py

SCRIPT="lab3_s26701.py"
REF_DIR="WMRpila"
ALL_REFS="$REF_DIR/saw1.jpg $REF_DIR/saw2.jpg $REF_DIR/saw3.jpg $REF_DIR/saw4.jpg"

echo "============================================"
echo " LAB3 - Deskryptory"
echo "============================================"
echo ""
echo "  [1]  Obraz:  saw1 → saw2        (ORB)"
echo "  [2]  Obraz:  saw1 → saw3        (ORB)"
echo "  [3]  Obraz:  saw1 → saw4        (ORB)"
echo "  [4]  Obraz:  saw1 → saw2        (SIFT)"
echo "  [5]  Wideo:  saw1.jpg            (ORB)"
echo "  [6]  Wideo:  wszystkie wzorce    (ORB)"
echo "  [7]  Wideo:  wszystkie wzorce    (SIFT)"
echo "  [8]  Wideo:  wszystkie wzorce    (BRISK)"
echo ""
echo -n "Wybierz [1-8]: "
read -r wybor

case "$wybor" in
    1)
        echo "→ Obraz: saw1 → saw2 (ORB)"
        python "$SCRIPT" --reference "$REF_DIR/saw1.jpg" --image "$REF_DIR/saw2.jpg" --method ORB
        ;;
    2)
        echo "→ Obraz: saw1 → saw3 (ORB)"
        python "$SCRIPT" --reference "$REF_DIR/saw1.jpg" --image "$REF_DIR/saw3.jpg" --method ORB
        ;;
    3)
        echo "→ Obraz: saw1 → saw4 (ORB)"
        python "$SCRIPT" --reference "$REF_DIR/saw1.jpg" --image "$REF_DIR/saw4.jpg" --method ORB
        ;;
    4)
        echo "→ Obraz: saw1 → saw2 (SIFT)"
        python "$SCRIPT" --reference "$REF_DIR/saw1.jpg" --image "$REF_DIR/saw2.jpg" --method SIFT
        ;;
    5)
        echo "→ Wideo: saw1.jpg (ORB)"
        python "$SCRIPT" --reference "$REF_DIR/saw1.jpg" --video "$REF_DIR/sawmovie.mp4" --method ORB
        ;;
    6)
        echo "→ Wideo: wszystkie wzorce (ORB)"
        python "$SCRIPT" --reference $ALL_REFS --video "$REF_DIR/sawmovie.mp4" --method ORB
        ;;
    7)
        echo "→ Wideo: wszystkie wzorce (SIFT)"
        python "$SCRIPT" --reference $ALL_REFS --video "$REF_DIR/sawmovie.mp4" --method SIFT
        ;;
    8)
        echo "→ Wideo: wszystkie wzorce (BRISK)"
        python "$SCRIPT" --reference $ALL_REFS --video "$REF_DIR/sawmovie.mp4" --method BRISK
        ;;
    *)
        echo "Nieznana opcja: $wybor"
        exit 1
        ;;
esac
