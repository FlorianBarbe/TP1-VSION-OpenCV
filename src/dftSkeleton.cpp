#include "opencv2/core.hpp"
#include "opencv2/core/utility.hpp"
#include "opencv2/imgproc.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/highgui.hpp"

#include <iostream>

using namespace cv;
using namespace std;

// JMN helping functions
Mat rotateImage(Mat src, float angle) {
	// Computing the center of the image
	Point2f src_center(src.cols/2.0f, src.rows/2.0f);
	// We rotate around the center from the angle 'angle' (in degrees)
	Mat rot_mat = getRotationMatrix2D(src_center, angle, 1.0);
	Mat dst;
	// We apply the affiner transformation
	warpAffine(src, dst, rot_mat, src.size());

	// Returning result
	return dst;
}


Mat rotateResizeImage(Mat src, float angle) {
	// Computing the center of the image
	Point2f src_center(src.cols/2.0f, src.rows/2.0f);
	// We rotate around the center from the angle 'angle' (in degrees)
	Mat rot = getRotationMatrix2D(src_center, angle, 1.0);
	
	// We compute the bounding rectangle of the rotated image (in order not to 'crop' the image)
	cv::Rect bbox = cv::RotatedRect(src_center,src.size(), angle).boundingRect();
  // adjust transformation matrix
  rot.at<double>(0,2) += bbox.width/2.0 - src_center.x;
  rot.at<double>(1,2) += bbox.height/2.0 - src_center.y;

	// Apply the transformation
  Mat dst;
  warpAffine(src, dst, rot, bbox.size());

	// Returning result
	return dst;
}


/// Original OpenCV example code (refactored)
static void help()
{
  printf("\nThis program demonstrated the use of the discrete Fourier transform (dft)\n"
         "The dft of an image is taken and it's power spectrum is displayed.\n"
         "Usage:\n"
         "./dft [image_name -- default ../imagesDeTest/D45r.pgm]\n");
}

const char* keys =
{
  "{@image|../imagesDeTest/peppers-512.png|input image file}"
};

// Computing the DFT within a function: we keep only the magnitude part of the DFT
Mat dft(Mat img)
{
	// Computing the optimal size oin case the image does not have a 'correct size'
	int M = getOptimalDFTSize( img.rows );
  int N = getOptimalDFTSize( img.cols );
  Mat padded;
  copyMakeBorder(img, padded, 0, M - img.rows, 0, N - img.cols, BORDER_CONSTANT, Scalar::all(0));

  Mat planes[] = {Mat_<float>(padded), Mat::zeros(padded.size(), CV_32F)};
  Mat complexImg;
  merge(planes, 2, complexImg);

  dft(complexImg, complexImg);

  // compute log(1 + sqrt(Re(DFT(img))**2 + Im(DFT(img))**2))
  split(complexImg, planes);
  magnitude(planes[0], planes[1], planes[0]);
  Mat mag = planes[0].clone();
  mag += Scalar::all(1);
  log(mag, mag);

  // crop the spectrum, if it has an odd number of rows or columns
  mag = mag(Rect(0, 0, mag.cols & -2, mag.rows & -2));

  int cx = mag.cols/2;
  int cy = mag.rows/2;

  // rearrange the quadrants of Fourier image
  // so that the origin is at the image center
  Mat tmp;
  Mat q0(mag, Rect(0, 0, cx, cy));
  Mat q1(mag, Rect(cx, 0, cx, cy));
  Mat q2(mag, Rect(0, cy, cx, cy));
  Mat q3(mag, Rect(cx, cy, cx, cy));

  q0.copyTo(tmp);
  q3.copyTo(q0);
  tmp.copyTo(q3);

  q1.copyTo(tmp);
  q2.copyTo(q1);
  tmp.copyTo(q2);

  normalize(mag, mag, 0, 1, NORM_MINMAX);

	return mag;
}


// Computing the DFT within a function
Mat dftComplex(Mat img)
{
  // Computing the optimal size in case the image does not have a 'correct size'
  int M = getOptimalDFTSize( img.rows );
  int N = getOptimalDFTSize( img.cols );
  Mat padded;
  copyMakeBorder(img, padded, 0, M - img.rows, 0, N - img.cols, BORDER_CONSTANT, Scalar::all(0));
  
  Mat planes[] = {Mat_<float>(padded), Mat::zeros(padded.size(), CV_32F)};
  Mat complexImg;
  merge(planes, 2, complexImg);
   
  dft(complexImg, complexImg,cv::DFT_SCALE|cv::DFT_COMPLEX_OUTPUT);
  
  return complexImg;
}


// Inverse DFT
// We suppose the input corresponds to a correct (!) DFT
Mat idft(Mat fourierTransform) {

  // IFDT
  cv::Mat inverseTransform;
  cv::dft(fourierTransform, inverseTransform, cv::DFT_INVERSE|cv::DFT_REAL_OUTPUT);
   
  // Back to 8-bits
  cv::Mat finalImage;
  inverseTransform.convertTo(inverseTransform, CV_8U);
   
  return inverseTransform;
}

void label(Mat& img, string text) {
	Mat overlay;
	img.copyTo(overlay);

	rectangle(overlay, Point(0, 0), Point(img.cols, 40), Scalar(0, 0, 0), -1);
	addWeighted(overlay, 0.6, img, 0.4, 0, img);

	putText(img, text, Point(10, 30), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255), 2);
}


// Main function
int main(int argc, const char ** argv)
{
  CommandLineParser parser(argc, argv, keys);
  string filename = parser.get<string>(0);

  Mat img = imread(filename.c_str(), IMREAD_GRAYSCALE);
  if( img.empty() )
  {
      help();
      printf("Cannot read image file: %s\n", filename.c_str());
      return -1;
  }
    
  //imshow("Original image", img);

	Mat mag = dft(img);
  //imshow("Spectrum magnitude", mag);

  // A vous de faire les appels necessaire pour 
  // 1) appliquer une rotation de 45 degres à l'image
  Mat imgRot = rotateImage(img, 45);
  // 2) appliquer la mem rotation en redimensionnant l'image
  Mat imgRotResize = rotateResizeImage(img, 45);  
	
  
  // Montrez les deux images resultat
  //imshow("Rotated Img", imgRot);
  //imshow("Rotated resize", imgRotResize);

  // Calcul de la DFT (en amplitude seulement) des images tournees
  Mat magRot = dft(imgRot);
  Mat magRotResize = dft(imgRotResize);

  // Montrez le resultat
  //imshow("Spectrum Rotated", magRot);
  //imshow("Spectrum Rotated Resized", magRotResize);
   
  // On calcule ici la DFT inverse de l'image originale
  Mat invImg;
  Mat testComplex = dftComplex(img);
  invImg = idft(testComplex);
  // et on montre le resultat
  //imshow("Inverse DFT", invImg);

  // Faites la meme chose pour les images tournees
  Mat invImgRot = idft(dftComplex(imgRot));
  Mat invImgRotResize = idft(dftComplex(imgRotResize));

  //Converrtiur toutes les FFT en 8bit
  // mag.convertTo(mag, CV_8U, 255);
  mag.convertTo(mag, CV_8U, 255);
  magRot.convertTo(magRot, CV_8U, 255);
  magRotResize.convertTo(magRotResize, CV_8U, 255);


  //redimensionner toutes les images à la mêmle hauteur
  int H = 400;
  double scale = double(H) / img.rows;


  resize(img, img, Size(), double(H) / img.rows, double(H) / img.rows);
  resize(mag, mag, Size(img.cols, img.rows));

  resize(imgRot, imgRot, Size(img.cols, img.rows));
  resize(magRot, magRot, Size(img.cols, img.rows));

  resize(imgRotResize, imgRotResize, Size(img.cols, img.rows));
  resize(magRotResize, magRotResize, Size(img.cols, img.rows));

  //mettre les légendes
  label(img, "Original");
  label(mag, "FFT Original");

  label(imgRot, "Rotated 45 deg");
  label(magRot, "FFT Rotated");

  label(imgRotResize, "Rotated + Resize");
  label(magRotResize, "FFT Rotated Resize");



  //imshow("Inverse DFT Rotated", invImgRot);
  //imshow("Inverse DFT Rotated Resized", invImgRotResize);
  
  // collage horizontal pour chaque ligne
  Mat row1, row2, row3;
  hconcat(vector<Mat>{ img, mag }, row1);
  hconcat(vector<Mat>{ imgRot, magRot }, row2);
  hconcat(vector<Mat>{ imgRotResize, magRotResize }, row3);

  //collage vertical final
  Mat finalDisplay;
  vconcat(vector<Mat>{ row1, row2, row3 }, finalDisplay);

  // affichage final
  namedWindow("All Results", WINDOW_NORMAL);
  imshow("All Results", finalDisplay);
  resizeWindow("All Results", 1500, 1000);



  
  waitKey();
  return 0;
}
