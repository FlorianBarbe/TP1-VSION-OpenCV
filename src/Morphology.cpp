#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"
#include "opencv2/highgui.hpp"

#include <iostream>
#include <vector>

using namespace cv;
using namespace std;


// ===============================
//      BINARISATION (OTSU)
// ===============================
Mat toBinaryOtsu(const Mat& src) {
    Mat binary;
    threshold(src, binary, 0, 255, THRESH_BINARY | THRESH_OTSU);
    return binary;
}


// =========================================================
//   APPLIQUE UNE OPÉRATION MORPHOLOGIQUE AVEC STRUCTURANT
// =========================================================
// kernel = matrice 3x3 contenant 0 ou 1
// si kernel[y][x] == 1 → le pixel voisin est pris en compte
// =========================================================

// ---- EROSION avec structurant générique ----
Mat erosionCustom(const Mat& src, const vector<vector<int>>& K) {
    Mat dst = src.clone();

    for (int y = 1; y < src.rows - 1; y++) {
        for (int x = 1; x < src.cols - 1; x++) {

            bool ok = true;

            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    if (K[j + 1][i + 1] == 1) {
                        if (src.at<uchar>(y + j, x + i) == 0)
                            ok = false;
                    }
                }
            }
            dst.at<uchar>(y, x) = ok ? 255 : 0;
        }
    }
    return dst;
}


// ---- DILATATION avec structurant générique ----
Mat dilatationCustom(const Mat& src, const vector<vector<int>>& K) {
    Mat dst = src.clone();

    for (int y = 1; y < src.rows - 1; y++) {
        for (int x = 1; x < src.cols - 1; x++) {

            bool ok = false;

            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    if (K[j + 1][i + 1] == 1) {
                        if (src.at<uchar>(y + j, x + i) == 255)
                            ok = true;
                    }
                }
            }
            dst.at<uchar>(y, x) = ok ? 255 : 0;
        }
    }
    return dst;
}


// ===============================
//  OUVERURE  (erosion -> dilatation)
// ===============================
Mat ouverture(const Mat& img, const vector<vector<int>>& K) {
    return dilatationCustom(erosionCustom(img, K), K);
}

// ===============================
//  FERMETURE (dilatation -> erosion)
// ===============================
Mat fermeture(const Mat& img, const vector<vector<int>>& K) {
    return erosionCustom(dilatationCustom(img, K), K);
}


// ===============================
//               MAIN
// ===============================
int main() {

    Mat img = imread("../imagesDeTest/tlgt.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Erreur : image introuvable" << endl;
        return -1;
    }

    Mat bin = toBinaryOtsu(img);

    // ========================================
  //      STRUCTURANTS 3×3
  // ========================================

    vector<vector<int>> K_full = {
        {1,1,1},
        {1,1,1},
        {1,1,1}
    };

    vector<vector<int>> K_cross = {
        {0,1,0},
        {1,1,1},
        {0,1,0}
    };

    vector<vector<int>> K_diag = {
        {1,0,1},
        {0,1,0},
        {1,0,1}
    };

    vector<vector<int>> K_vertical = {
        {0,1,0},
        {0,1,0},
        {0,1,0}
    };

    vector<vector<int>> K_horizontal = {
        {0,0,0},
        {1,1,1},
        {0,0,0}
    };

    vector<vector<int>> K_ring = {
        {1,1,1},
        {1,0,1},
        {1,1,1}
    };

    // ========================================
    //      MORPHO POUR CHAQUE STRUCTURANT
    // ========================================

    auto print_diff = [&](string name, const vector<vector<int>>& K)
        {
            Mat ero = erosionCustom(bin, K);
            Mat dil = dilatationCustom(bin, K);
            Mat diff = dil - ero;

            imshow(name + " - Diff (Dilatation - Erosion)", diff);
        };

    // ======== AFFICHAGE DES DIFFÉRENCES ========

    print_diff("Plein_3x3", K_full);
    print_diff("Croix_3x3", K_cross);
    print_diff("Diagonales_3x3", K_diag);
    print_diff("Vertical_3x3", K_vertical);
    print_diff("Horizontal_3x3", K_horizontal);
    print_diff("Anneau_3x3", K_ring);

    waitKey();




    vector<vector<int>> K_4x4 = {
   {1,1,1,1},
   {1,1,1,1},
   {1,1,1,1},
   {1,1,1,1}
    };


    vector<vector<int>> K_5x5 = {
       {1,1,1,1,1},
       {1,1,1,1,1},
       {1,1,1,1,1},
       {1,1,1,1,1},
       {1,1,1,1,1}
    };

    vector<vector<int>> K_6x6 = {
    {1,1,1,1,1,1},
    {1,1,1,1,1,1},
    {1,1,1,1,1,1},
    {1,1,1,1,1,1},
    {1,1,1,1,1,1},
    {1,1,1,1,1,1}
    };
    vector<vector<int>> K_7x7 = {
    {1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1}
    };

    vector<vector<int>> K_8x8 = {
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1}
    };



    /*
    // ---- 4x4 ----
    Mat ero4 = erosionCustom(bin, K_4x4);
    Mat dil4 = dilatationCustom(bin, K_4x4);
    Mat open4 = ouverture(bin, K_4x4);
    Mat close4 = fermeture(bin, K_4x4);
    Mat diff4 = dil4 - ero4;
    imshow("Carre 4x4 - Diff (Dilatation - Erosion)", diff4);

    // ---- 5x5 ----
    Mat ero5 = erosionCustom(bin, K_5x5);
    Mat dil5 = dilatationCustom(bin, K_5x5);
    Mat open5 = ouverture(bin, K_5x5);
    Mat close5 = fermeture(bin, K_5x5);
    Mat diff5 = dil5 - ero5;
    imshow("Carre 5x5 - Diff (Dilatation - Erosion)", diff5);


	// ---- 6x6 ----
	Mat ero6 = erosionCustom(bin, K_6x6);   
	Mat dil6 = dilatationCustom(bin, K_6x6);   
	Mat open6 = ouverture(bin, K_6x6);
	Mat close6 = fermeture(bin, K_6x6);
	Mat diff6 = dil6 - ero6;
	imshow("Carre 6x6 - Diff (Dilatation - Erosion)", diff6);

	// ---- 7x7 ----    
	Mat ero7 = erosionCustom(bin, K_7x7);
	Mat dil7 = dilatationCustom(bin, K_7x7);
	Mat open7 = ouverture(bin, K_7x7);
	Mat close7 = fermeture(bin, K_7x7);
	Mat diff7 = dil7 - ero7;
	imshow("Carre 7x7 - Diff (Dilatation - Erosion)", diff7);

	// ---- 8x8 ----
	Mat ero8 = erosionCustom(bin, K_8x8);
	Mat dil8 = dilatationCustom(bin, K_8x8);
	Mat open8 = ouverture(bin, K_8x8);
	Mat close8 = fermeture(bin, K_8x8);
	Mat diff8 = dil8 - ero8;
	imshow("Carre 8x8 - Diff (Dilatation - Erosion)",
        diff8);
*/

/*	Mat diff_ero_dil = diff8 - diff;
	imshow("Diff 8x8 - Diff 3x3 (Dilatation - Erosion)", diff_ero_dil);
*/

    waitKey();


    waitKey();
    return 0;
}
