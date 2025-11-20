//
//  main.cpp
//  VSION-TP1
//
//  Created by Jean-Marie Normand on 04/02/2016.
//  Copyright © 2016 Jean-Marie Normand. All rights reserved.
//

#include <iostream>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

// no idea why on the virtual box the keycode is completely wrong
#define ESC_KEY      27
#define ESC_KEY_VM   1048603 // should be 27

#define Q_KEY        113
#define Q_KEY_VM     1048689 // should be 113

using namespace std;
using namespace cv;


int main(int argc, const char* argv[]) {
	// the OpenCV data structure storing the image
	Mat im;

	// the (default) name of the image file
	String imName = "../imagesDeTest/f1.jpg";

	// If we give an argument then open it instead of the default image
	if (argc == 2) {
		imName = argv[1];
	}

	// Reading the image (and forcing it to grayscale)	   
	im = imread(imName, IMREAD_GRAYSCALE);

	// on suppose une image ’im’ de type Mat deja creee
	// ou chargee depuis un fichier
	int nbL = im.rows/2;
	int nbC = im.cols/2;
	Mat monImg;
	monImg.create(nbL, nbC, im.type());
	// on cree donc une image
	// de nbL ’rows’, nbC ’cols’
	// et du meme type que ’img’
	// NB : pour les ’rows’ et ’cols’ voir plus haut

	for (int i = 0; i < monImg.rows; i++) {
		for (int j = 0; j < monImg.cols; j++) {
			monImg.at<uchar>(i, j) = im.at<uchar>(2*i, 2*j);// ce que vous voulez !
		}
	}
	
	/*
	if (!im.data || im.empty() || (im.rows == 0) || (im.cols == 0)) {
		cout << "Could not load image !" << endl;
		cout << "Exiting now..." << endl;
		return 1;
	}
	*/

	if (!monImg.data || monImg.empty() || (monImg.rows == 0) || (monImg.cols == 0)) {
		cout << "Could not load image !" << endl;
		cout << "Exiting now..." << endl;
		return 1;
	}
	//--------AFFICHAGE IMAGE DE BASE ET RESISED----------//
	/*
	// Creating a window to display some images
	namedWindow("Original image");
	// Displaying the loaded image in the named window
	imshow("Original image", im);
	namedWindow("Transformed image");

	imshow("Transformed image", monImg);
	*/

	//--------LES FILTRES----------//
	// Pour les petites matrices, on peut les initiliser ainsi:

	Mat A = (1/16.)*(Mat_<double>(3, 3) << 1,2,1,2,4,2,1,2,1);
	cout << "A = " << endl << " " << A << endl;

	Mat B = (1 / 9.) * (Mat_<double>(3, 3) << 1,1,1,1,1,1,1,1,1);
	cout << "B = " << endl << " " << B << endl;

	Mat C = (Mat_<double>(3, 3) << 1,-3,1,-3,9,-3,1,-3,1);
	cout << "C = " << endl << " " << C << endl;

	Mat D = (Mat_<double>(3, 3) << -1,0,1,-2,0,2,-1,0,1);
	cout << "D = " << endl << " " << D << endl;

	// Correction : fournir exactement 9 valeurs pour 3x3
	Mat E = (Mat_<double>(3, 3) << 0, -1, -1,1, 0, -1,0, -1, 1);

	Mat F = (Mat_<double>(3, 3) << 0,1,0,1,-4,1,0,1,0);
	cout << "F = " << endl << " " << F << endl;


	//====Calculs des images filtrées====//

	Mat dstA;
	dstA.create(im.rows, im.cols, im.type());
	filter2D(im,dstA,-1,A);

	Mat dstB;
	dstB.create(im.rows, im.cols, im.type());
	filter2D(im, dstB, -1, B);

	Mat dstC;
	dstC.create(im.rows, im.cols, im.type());
	filter2D(im, dstC, -1, C);

	Mat dstD;
	dstD.create(im.rows, im.cols, im.type());
	filter2D(im, dstD, -1, D);

	Mat dstE;
	dstE.create(im.rows, im.cols, im.type());
	filter2D(im, dstE, -1, E);

	Mat dstF;
	dstF.create(im.rows, im.cols, im.type());
	filter2D(im, dstF, -1, F);

	//légendes avant affichage
	putText(im, "Originale", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
	putText(dstA, "3.1", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
	putText(dstB, "3.2", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
	putText(dstC, "3.3", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
	putText(dstD, "3.4", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
	putText(dstE, "3.5", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
	putText(dstF, "3.6", Point(20, 30), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);



	//====affichages des fenetres et des images filtrées====//
	//=== Concatenation horizontale ===//
	Mat all;
	hconcat(vector<Mat>{ im, dstA, dstB, dstC, dstD, dstE, dstF }, all);

	namedWindow("All filters");
	namedWindow("All filters", WINDOW_NORMAL);
	resizeWindow("All filters", 1800, 400);
	imshow("All filters", all);

/*	
	namedWindow("A");
	imshow("A", dstA);

	namedWindow("B");
	imshow("B", dstB);

	namedWindow("C");
	imshow("C", dstC);
	
	namedWindow("D");
	imshow("D", dstD);
	
	namedWindow("E");
	imshow("E", dstE);
	
	namedWindow("F");
	imshow("F", dstF);
	*/ 

	// Based on the code above (and on the TP's subject)
	// You need to add some code here to create a new image
	// and resize manually the original image (the one called 'im')
	// Then you need to display it in a new OpenCV window (see above)


	 // Waiting for the user to press ESCAPE before exiting the application	
	int key = 0;

	// you may need to change ESC_KEY to ESC_KEY_VM
	// and Q_KEY to Q_KEY_VM
	while ((key != ESC_KEY) && (key != Q_KEY)) {
		key = waitKey(1);
	}

	destroyAllWindows();

	return 0;
}
